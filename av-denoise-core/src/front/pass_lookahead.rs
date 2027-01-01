use anyhow::Context;

use super::FrameFront;
use super::pass_gather::MAPPED_REFINE_RADIUS;
use crate::engine::align::StorageAlign;
use crate::engine::io::copy as copy_words_into;
use crate::engine::timing::timed;
use crate::gpu::{GpuBuffer, WORD_BYTES};
use crate::motion::MotionCtx;
use crate::motion::block_match::{MatchTargets, run_seeded_refine};
use crate::motion::flow::compose::{ComposeScratch, ComposedSceneLags};
use crate::motion::luma_ring::RingRole;
use crate::motion::pass::constants::STATS_CUT;
use crate::motion::pass::ring::PAIR_STATS_WORDS;
use crate::noise::scene::kernels::PassRing;
use crate::noise::temporal::MotionFieldShape;

/// The frame stream frame `frame` is read against, when `pushed` frames have arrived.
fn reading_neighbour(frame: u32, pushed: u32) -> Option<u32> {
    let next = frame + 1;
    if next < pushed {
        return Some(next);
    }

    frame.checked_sub(1)
}

impl FrameFront {
    /// Counts stream frame `frame` as pushed into the look-ahead of a front on the motion pass,
    /// and reads every frame whose motion is ready.
    pub(super) fn push_onto_pass_lookahead(&mut self, frame: u32) -> Result<(), anyhow::Error> {
        if self.lookahead().has_pyramid() {
            let client = self.client.clone();
            timed(&client, self, move |front| front.build_reading_pyramid(frame))?;
        }
        self.lookahead_mut().pushed += 1;

        self.read_pass_frames(None)
    }

    /// Reads every held frame up to stream frame `last` on a front on the motion pass.
    pub(super) fn read_pass_frames_through(&mut self, last: u32) -> Result<(), anyhow::Error> {
        if !self.groups_on_motion_pass() {
            return Ok(());
        }

        self.read_pass_frames(Some(last))
    }

    /// Empties the reading slots a luma front shares, at a stream's first push.
    pub(super) fn clear_shared_readings(&self) {
        if let Some(RingRole::Writer(ring)) = self.luma_motion.as_ref() {
            ring.clear_readings();
        }
    }

    /// Reads the held frames in stream order, each once the motion it follows is ready, and every
    /// frame up to `through` regardless.
    fn read_pass_frames(&mut self, through: Option<u32>) -> Result<(), anyhow::Error> {
        let runs_own_pass = !self.reads_pass_fields();
        if let (Some(last), true) = (through, runs_own_pass) {
            let last_centre = self.frame_pass().pass_frame(last);
            self.record_centres_through(last_centre);
        }

        loop {
            let lookahead = self.lookahead();
            let frame = lookahead.read;
            let pushed = lookahead.pushed;
            if frame >= pushed {
                return Ok(());
            }

            let forced = through.is_some_and(|last| frame <= last);
            let ready = self.reading_ready(frame);
            if !forced && !ready {
                return Ok(());
            }

            let neighbour = reading_neighbour(frame, pushed);
            let client = self.client.clone();
            timed(&client, self, move |front| {
                front.read_pass_frame(frame, neighbour)
            })?;
            self.lookahead_mut().read += 1;
        }
    }

    /// Whether the motion the noise reading of stream frame `frame` follows is ready.
    fn reading_ready(&self, frame: u32) -> bool {
        if let Some(RingRole::Reader(ring)) = self.luma_motion.as_ref()
            && self.reads_pass_fields()
        {
            if self.scene.is_some() {
                let frame_u64 = u64::from(frame);
                return ring.composed_scene_lags(frame_u64).is_some()
                    || ring.scene_pass_ring(frame_u64).is_some();
            }

            let shared = ring.read_reading(frame);
            return shared.is_some();
        }

        let pass = self
            .frame_pass
            .as_ref()
            .expect("only a front on the motion pass reads along it");
        let centre = pass.pass_frame(frame);

        pass.centre_ready(centre)
    }

    /// Reads and records the noise of stream frame `frame` against stream frame `neighbour`,
    /// along the pass's motion between the two.
    fn read_pass_frame(&mut self, frame: u32, neighbour: Option<u32>) -> Result<(), anyhow::Error> {
        let lookahead = self.lookahead();
        let input = lookahead.input.clone();
        let slot = lookahead.slot(frame);

        if self.scene.is_some() || self.guides_only {
            self.noise.queue_spectrum(&input, slot)?;
            self.noise.record_reading(slot, frame)?;
            return self.queue_scene_cells(frame);
        }

        let Some(neighbour) = neighbour else {
            self.noise.queue_lone_stats(&input, slot)?;
            self.noise.queue_reading(slot)?;
            self.noise.record_reading(slot, frame)?;
            return self.queue_scene_cells(frame);
        };

        let pair_stats = self.follow_reading_motion(frame, neighbour)?;

        let neighbour_slot = self.lookahead().slot(neighbour);
        let pass = self
            .frame_pass
            .as_ref()
            .expect("only a front on the motion pass reads along it");
        let grid = &pass.grid;
        let field = MotionFieldShape {
            offset: 0,
            step: grid.step,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
        };

        self.noise.queue_spatial_stats(&input, slot)?;
        self.noise
            .queue_compensated_stats(&input, slot, neighbour_slot, &pass.reading_vectors, field)?;
        self.noise.queue_cut_gate(slot, &pair_stats, STATS_CUT)?;
        self.noise.queue_reading(slot)?;
        self.noise.record_reading(slot, frame)?;

        self.queue_scene_cells(frame)
    }

    /// Reads the cells of stream frame `frame` along its pass, on a front with a scene reading.
    fn queue_scene_cells(&mut self, frame: u32) -> Result<(), anyhow::Error> {
        let reads_ring = self.reads_pass_fields();
        if self.scene.is_none() {
            return Ok(());
        }

        let stream_frame = u64::from(frame);
        if let Some(RingRole::Reader(ring)) = self.luma_motion.clone()
            && reads_ring
        {
            if let Some(shared) = ring.composed_scene_lags(stream_frame) {
                let lags = &shared.lags;
                let scene_ring = PassRing {
                    vectors: &lags.vectors,
                    offsets: &lags.offsets,
                    confidence: &lags.confidence,
                    stats: &lags.stats,
                    layout: &lags.layout,
                };
                let follows_a_frame = frame > 0 && shared.held.contains(&-1);
                let pair_stats = follows_a_frame.then(|| {
                    let offset = lags.layout.stats_offset(0, -1) as u64;
                    lags.stats.range(offset, PAIR_STATS_WORDS * WORD_BYTES)
                });

                let scene = self.scene.as_mut().expect("checked scene.is_some()");
                return scene.queue_frame_with_grid(
                    &self.client,
                    &scene_ring,
                    &shared.vector_grid,
                    0,
                    stream_frame,
                    &shared.held,
                    pair_stats,
                );
            }

            let shared = ring.scene_pass_ring(stream_frame).with_context(|| {
                format!("the luma pass has not shared the motion pass of stream frame {frame}")
            })?;
            let client = self.client.clone();
            let align = StorageAlign::from_gpu_client(&client);
            let pass = self
                .frame_pass
                .as_mut()
                .expect("a reader front with a scene reading has a FramePass");
            let (composed, scratch) = match pass.chroma_scene_lags.as_ref() {
                Some(pair) => pair,
                None => {
                    let lags = ComposedSceneLags::new(&client, &shared.vector_grid, align)?;
                    let scratch = ComposeScratch::new(&client, 4)?;
                    pass.chroma_scene_lags = Some((lags, scratch));
                    pass.chroma_scene_lags.as_ref().expect("just initialized")
                },
            };
            shared.compose_into(&client, scratch, composed)?;
            let scene_ring = PassRing {
                vectors: &composed.vectors,
                offsets: &composed.offsets,
                confidence: &composed.confidence,
                stats: &composed.stats,
                layout: &composed.layout,
            };
            let follows_a_frame = frame > 0 && shared.held.contains(&-1);
            let pair_stats = follows_a_frame.then(|| {
                let offset = composed.layout.stats_offset(0, -1) as u64;
                composed.stats.range(offset, PAIR_STATS_WORDS * WORD_BYTES)
            });

            let scene = self.scene.as_mut().expect("checked scene.is_some()");
            return scene.queue_frame_with_grid(
                &self.client,
                &scene_ring,
                &shared.vector_grid,
                0,
                stream_frame,
                &shared.held,
                pair_stats,
            );
        }

        let client = self.client.clone();
        let writer_ring = match self.luma_motion.as_ref() {
            Some(RingRole::Writer(ring)) => Some(ring.clone()),
            _ => None,
        };
        let width = self.width;
        let height = self.height;
        let pass = self
            .frame_pass
            .as_mut()
            .expect("a front with a scene reading runs the motion pass");
        let centre = pass.pass_frame(frame);
        let held = pass.held_lags(centre);

        if let Some(ring) = writer_ring {
            let vector_grid = crate::motion::pass::grid::PassGrid::for_level(
                width,
                height,
                &crate::motion::pass::params::FINE,
            );
            let slot = ring.acquire_scene_lags_slot(&client, vector_grid, stream_frame)?;
            pass.compose_scene_lags_into(&client, centre, &held, &slot)?;
            ring.publish_scene_lags(stream_frame, vector_grid, held.clone());

            let scene_ring = PassRing {
                vectors: &slot.vectors,
                offsets: &slot.offsets,
                confidence: &slot.confidence,
                stats: &slot.stats,
                layout: &slot.layout,
            };
            let follows_a_frame = frame > 0 && held.contains(&-1);
            let pair_stats = follows_a_frame.then(|| {
                let offset = slot.layout.stats_offset(0, -1) as u64;
                slot.stats.range(offset, PAIR_STATS_WORDS * WORD_BYTES)
            });

            let scene = self.scene.as_mut().expect("checked scene.is_some()");
            return scene.queue_frame(&self.client, &scene_ring, 0, stream_frame, &held, pair_stats);
        }

        pass.compose_scene_lags(&client, centre, &held)?;

        let own = pass.own();
        let scene_ring = PassRing {
            vectors: &own.scene_lags.vectors,
            offsets: &own.scene_lags.offsets,
            confidence: &own.scene_lags.confidence,
            stats: &own.scene_lags.stats,
            layout: &own.scene_lags.layout,
        };

        let follows_a_frame = frame > 0 && held.contains(&-1);
        let pair_stats = follows_a_frame.then(|| pass.scene_prev_pair_stats());

        let scene = self.scene.as_mut().expect("checked scene.is_some()");
        scene.queue_frame(&self.client, &scene_ring, 0, stream_frame, &held, pair_stats)
    }

    /// Writes the motion from stream frame `frame` to `neighbour` into the pass's reading vectors,
    /// and returns the pass's stats buffer for the pair.
    fn follow_reading_motion(&mut self, frame: u32, neighbour: u32) -> Result<GpuBuffer, anyhow::Error> {
        if let Some(RingRole::Reader(ring)) = self.luma_motion.as_ref()
            && self.reads_pass_fields()
        {
            let shared = ring.read_reading(frame);
            let shared = shared.with_context(|| {
                format!("the luma pass has not shared the reading motion of stream frame {frame}")
            })?;
            self.refine_reading_motion(frame, neighbour, &shared.motion)?;

            return Ok(shared.pair_stats);
        }

        let client = self.client.clone();
        let pass = self
            .frame_pass
            .as_mut()
            .expect("only a front on the motion pass reads along it");
        let centre = pass.pass_frame(frame);
        let neighbour = pass.pass_frame(neighbour);
        let pair_stats = pass.gather_reading(&client, centre, neighbour)?;

        let Some(RingRole::Writer(ring)) = self.luma_motion.as_ref() else {
            return Ok(pair_stats);
        };

        ring.share_reading(&client, &pass.reading_vectors, &pair_stats, &pass.grid, frame)?;

        Ok(pair_stats)
    }

    /// The single-level search a front reading the luma pass refines its motion with.
    pub(crate) fn mapped_refine_ctx(&self) -> MotionCtx {
        let pass = self
            .frame_pass
            .as_ref()
            .expect("only a front on the motion pass reads along it");

        pass.grid.single_level(MAPPED_REFINE_RADIUS)
    }

    /// Builds the pyramid of stream frame `frame`, on a front whose look-ahead keeps one.
    fn build_reading_pyramid(&self, frame: u32) -> Result<(), anyhow::Error> {
        let lookahead = self.lookahead();
        if !lookahead.has_pyramid() {
            return Ok(());
        }

        let refine_ctx = self.mapped_refine_ctx();
        let slot = lookahead.slot(frame);

        self.build_lookahead_pyramid(&refine_ctx, slot)
    }

    /// Refines the luma pass's `mapped` motion from stream frame `frame` to `neighbour` by one
    /// sample around each vector on the front's own frames.
    fn refine_reading_motion(
        &self,
        frame: u32,
        neighbour: u32,
        mapped: &GpuBuffer,
    ) -> Result<(), anyhow::Error> {
        let refine_ctx = self.mapped_refine_ctx();
        let pass = self
            .frame_pass
            .as_ref()
            .expect("only a front on the motion pass reads along it");
        let mv_len = refine_ctx.mv_stride() as usize;
        copy_words_into(&self.client, mapped, &pass.reading_vectors, mv_len)?;

        let lookahead = self.lookahead();
        let centre_slot = lookahead.slot(frame);
        let neighbour_slot = lookahead.slot(neighbour);
        let targets = MatchTargets {
            pyramid: lookahead.pyramid(),
            frame_count: lookahead.frames,
            centre_slot,
            neighbour_slots: &lookahead.slot_tables[neighbour_slot as usize],
            neighbours: 1,
            mv_field: &pass.reading_vectors,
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

        Ok(())
    }
}
