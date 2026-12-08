use anyhow::Context;
use cubecl::server::Handle;

use super::NlmDenoiser;
use crate::engine::copy_words_into;
use crate::engine::timing::timed;
use crate::motion::pass::kernels::STATS_CUT;
use crate::motion::pass::ring::PAIR_STATS_WORDS;
use crate::motion::{FieldLayout, MatchTargets, MotionCtx, RingRole, map_luma_fields, run_seeded_refine};
use crate::nlmeans::dispatch::MAPPED_REFINE_RADIUS;
use crate::noise::StatsMotion;

/// The frame stream frame `frame` is read against, when `pushed` frames have arrived.
///
/// It is the frame after it, or the frame before it for the last frame of a stream.
fn reading_neighbour(frame: u32, pushed: u32) -> Option<u32> {
    let next = frame + 1;
    if next < pushed {
        return Some(next);
    }

    frame.checked_sub(1)
}

impl NlmDenoiser {
    /// Counts stream frame `frame` as pushed into the look-ahead of a front on the motion pass, and
    /// reads every frame whose motion is ready.
    ///
    /// A front that refines the luma pass's motion also builds the frame's pyramid.
    pub(super) fn push_onto_pass_lookahead(&mut self, frame: u32) -> Result<(), anyhow::Error> {
        let client = self.client.clone();
        timed(&client, self, move |front| front.build_reading_pyramid(frame))?;
        self.lookahead_mut().pushed += 1;

        self.read_pass_frames(None)
    }

    /// Reads every held frame up to stream frame `last` on a front on the motion pass, running the
    /// pass through `last` with the frames there are.
    ///
    /// It does nothing on a front off the pass, which reads each frame as it is pushed.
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
            self.run_pass_through(last_centre)?;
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
    ///
    /// It is once the frame's own pass has run, or once the luma front has shared its motion.
    fn reading_ready(&self, frame: u32) -> bool {
        if let Some(RingRole::Reader(ring)) = self.luma_motion.as_ref()
            && self.reads_pass_fields()
        {
            let shared = ring.read_reading(frame);
            return shared.is_some();
        }

        let pass = self
            .frame_pass
            .as_ref()
            .expect("only a front on the motion pass reads along it");

        let centre = pass.pass_frame(frame);

        pass.ran_centre(centre)
    }

    /// Reads and records the noise of stream frame `frame` against stream frame `neighbour`, along
    /// the pass's motion between the two.
    ///
    /// A stream of one frame has no neighbour, and a pair the pass flags as crossing a scene cut has
    /// no use, so either frame keeps only its Immerkær values. Each reading also pools into the
    /// colour cells, on a front that measures them.
    fn read_pass_frame(&mut self, frame: u32, neighbour: Option<u32>) -> Result<(), anyhow::Error> {
        let lookahead = self.lookahead();
        let input = lookahead.input.clone();
        let slot = lookahead.slot(frame);

        let Some(neighbour) = neighbour else {
            self.noise.queue_lone_stats(&input, slot)?;
            self.noise.queue_reading(slot)?;
            self.noise.queue_colour_cells(slot, frame)?;
            self.noise.record_reading(slot, frame);
            return self.queue_scene_cells(frame);
        };

        let pair_stats = self.follow_reading_motion(frame, neighbour)?;

        let neighbour_slot = self.lookahead().slot(neighbour);
        let pass = self
            .frame_pass
            .as_ref()
            .expect("only a front on the motion pass reads along it");
        let grid = &pass.grid;
        let motion = StatsMotion {
            mv_field: &pass.reading_vectors,
            mv_len: grid.mv_stride() as usize,
            mv_offset: 0,
            step: grid.step,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
        };

        self.noise.queue_spatial_stats(&input, slot)?;
        self.noise
            .queue_compensated_stats(&input, slot, neighbour_slot, motion)?;
        self.noise.queue_cut_gate(slot, &pair_stats, STATS_CUT);
        self.noise.queue_reading(slot)?;
        self.noise.queue_colour_cells(slot, frame)?;
        self.noise.record_reading(slot, frame);

        self.queue_scene_cells(frame)
    }

    /// Reads the cells of stream frame `frame` along its pass, on a front with a scene reading.
    ///
    /// The cut flag of the pair ending at the frame comes from the frame's own lag to the frame
    /// before it.
    fn queue_scene_cells(&mut self, frame: u32) -> Result<(), anyhow::Error> {
        let Some(scene) = self.scene.as_mut() else {
            return Ok(());
        };

        let pass = self
            .frame_pass
            .as_ref()
            .expect("a front with a scene reading runs the motion pass");
        let centre = pass.pass_frame(frame);
        let (ring, centre_slot, held) = pass.held_lags(centre);

        // The stream's first frame has no frame before it, only the pass's copies of itself.
        let follows_a_frame = frame > 0 && held.contains(&-1);
        let pair_stats = follows_a_frame.then(|| pass.reading_pair_stats(centre, centre - 1));

        let stream_frame = u64::from(frame);
        scene.queue_frame(
            &self.client,
            ring,
            centre_slot,
            stream_frame,
            &held,
            pair_stats.as_ref(),
        )
    }

    /// Writes the motion from stream frame `frame` to `neighbour` into the pass's reading vectors,
    /// and returns the pass's stats words for the pair.
    ///
    /// A front running its own pass copies the lag from the frame's pass, and shares it and the
    /// stats with the chroma front when it writes the luma ring. A front reading the luma pass
    /// refines the shared lag on its own frames.
    fn follow_reading_motion(&mut self, frame: u32, neighbour: u32) -> Result<Handle, anyhow::Error> {
        if let Some(RingRole::Reader(ring)) = self.luma_motion.as_ref()
            && self.reads_pass_fields()
        {
            let shared = ring.read_reading(frame);
            let shared = shared.with_context(|| {
                format!("the luma pass has not shared the reading motion of stream frame {frame}")
            })?;
            self.refine_reading_motion(frame, neighbour, &shared.motion);

            return Ok(shared.pair_stats);
        }

        let client = self.client.clone();
        let pass = self
            .frame_pass
            .as_mut()
            .expect("only a front on the motion pass reads along it");
        let centre = pass.pass_frame(frame);
        let neighbour = pass.pass_frame(neighbour);
        pass.gather_reading(&client, centre, neighbour)?;
        let pair_stats = pass.reading_pair_stats(centre, neighbour);

        let Some(RingRole::Writer(ring)) = self.luma_motion.as_ref() else {
            return Ok(pair_stats);
        };

        let luma = FieldLayout::window(&pass.grid);
        let chroma = ring.window_layout();
        let shared = ring.reading_slot(frame);
        map_luma_fields(
            &client,
            &pass.reading_vectors,
            luma,
            &shared.motion,
            chroma,
            ring.subsampling(),
            1,
        );

        let stats_words = PAIR_STATS_WORDS as usize;
        copy_words_into(&client, &pair_stats, &shared.pair_stats, stats_words);

        Ok(pair_stats)
    }

    /// The single-level search a front reading the luma pass refines its motion with.
    pub(super) fn mapped_refine_ctx(&self) -> MotionCtx {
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
    /// sample around each vector on the front's own frames, into the pass's reading vectors.
    fn refine_reading_motion(&self, frame: u32, neighbour: u32, mapped: &Handle) {
        let refine_ctx = self.mapped_refine_ctx();
        let pass = self
            .frame_pass
            .as_ref()
            .expect("only a front on the motion pass reads along it");
        let mv_len = refine_ctx.mv_stride() as usize;
        copy_words_into(&self.client, mapped, &pass.reading_vectors, mv_len);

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
        );
    }
}
