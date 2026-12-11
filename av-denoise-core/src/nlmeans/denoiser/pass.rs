use cubecl::prelude::*;
use cubecl::server::Handle;

use super::NlmDenoiser;
use super::sizes::BufferSize;
use crate::engine::align::StorageAlign;
use crate::engine::copy_words_into;
use crate::engine::timing::timed;
use crate::motion::pass::grid::{PassGrid, fine_motion_ctx};
use crate::motion::pass::kernels::{GATHER_WORDS, pass_frame_plane, pass_gather_lags};
use crate::motion::pass::params::{FINE, PassParams};
use crate::motion::pass::ring::{PassRing, RingLayout, pass_reach};
use crate::motion::pass::run::{MotionPass, WindowFrames};
use crate::motion::{
    AFFINE_WORDS,
    ConfidencePlanes,
    FieldLayout,
    LumaMotionRing,
    MatchTargets,
    ModelRing,
    MotionCtx,
    RingRole,
    SharedMotion,
    compose_gaps,
    map_luma_confidence,
    map_luma_fields,
    pyramid_pixels_per_frame,
    run_compose_models,
    run_seeded_refine,
};
use crate::nlmeans::dispatch::MAPPED_REFINE_RADIUS;
use crate::nlmeans::mirror::MirroredBuffer;

const PLANE_THREADS: u32 = 256;
const GATHER_THREADS: u32 = 64;
/// Centre slots the pass ring keeps beyond the frames a centre waits for its grouping.
const RING_MARGIN: u32 = 2;
/// An affine model with no motion, `m00, m01, m10, m11, tx, ty`.
const IDENTITY_AFFINE: [f32; AFFINE_WORDS as usize] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// The centre slots the pass ring of a front holds.
pub(crate) fn ring_depth(temporal_radius: u32, lookahead: u32) -> u32 {
    2 * temporal_radius + lookahead + RING_MARGIN
}

/// The neighbour fields a front with a `temporal_radius` window gathers, `None` for a front with
/// no neighbours.
fn gathered_neighbours(temporal_radius: u32) -> Option<u32> {
    let neighbours = 2 * temporal_radius;

    (neighbours > 0).then_some(neighbours)
}

/// The last frame of the window the pass of `centre` wants.
///
/// It is `reach` frames past the centre, and frame `2 * reach` for a centre closer than `reach`
/// to the stream's start.
fn wanted_last(centre: u64, reach: u64) -> u64 {
    centre.max(reach) + reach
}

/// The first frame and frame count of the window the pass of `centre` runs over, once `added`
/// frames have arrived.
///
/// The window holds up to `2 * reach + 1` frames up to the last frame the pass wants, or up to the
/// last frame added when that comes sooner.
pub(crate) fn pass_window(centre: u64, reach: u64, added: u64) -> (u64, u32) {
    let wanted = wanted_last(centre, reach);
    let last = wanted.min(added - 1);
    let first = last.saturating_sub(2 * reach);
    let frames = (last + 1 - first) as u32;

    (first, frames)
}

/// The camera models one centre's pass reads, for a window reaching `reach` frames either side.
pub(crate) struct PassCameras {
    /// One model per lag of the window, in window order.
    pub(crate) lag_cameras: Handle,
    /// One model per adjacent pair of the window.
    pub(crate) step_cameras: Handle,
    max_steps: u32,
}

impl PassCameras {
    /// Cameras that start as no motion, which a window without composed models keeps.
    pub(crate) fn new(client: &Client, reach: u32) -> Self {
        let max_steps = 2 * reach;
        let cameras: Vec<f32> = (0..max_steps).flat_map(|_| IDENTITY_AFFINE).collect();
        let camera_bytes = f32::as_bytes(&cameras);

        Self {
            lag_cameras: client.create_from_slice(camera_bytes),
            step_cameras: client.create_from_slice(camera_bytes),
            max_steps,
        }
    }

    /// Composes the models from `models` for the window from `first` holding `frames` frames around
    /// `centre`.
    ///
    /// Both gap tables upload before the first dispatch, since an upload ends a device span.
    #[expect(dead_code, reason = "legacy CubeCL removed in Wave 4")]
    pub(crate) fn compose(&self, client: &Client, models: &ModelRing, centre: u64, first: u64, frames: u32) {
        let lag_frames: Vec<u32> = (first..first + u64::from(frames))
            .map(|frame| frame as u32)
            .collect();
        let centre_index = (centre - first) as u32;

        self.compose_frames(client, models, &lag_frames, centre_index);
    }

    /// Composes the models from `models` for a window holding stream frames `lag_frames`, whose
    /// centre sits at `centre_index`.
    ///
    /// A frame listed twice composes as no motion between its two places.
    pub(crate) fn compose_frames(
        &self,
        client: &Client,
        models: &ModelRing,
        lag_frames: &[u32],
        centre_index: u32,
    ) {
        let frames = lag_frames.len() as u32;
        let steps = frames.saturating_sub(1);
        if steps == 0 {
            return;
        }

        let max_steps = self.max_steps;
        let ring_depth = models.depth();
        let lag_gaps = compose_gaps(lag_frames, centre_index as usize, max_steps as usize, ring_depth);
        let lag_gap_bytes = u32::as_bytes(&lag_gaps);
        let lag_gap_table = client.create_from_slice(lag_gap_bytes);

        let step_gaps: Vec<u32> = lag_frames
            .windows(2)
            .flat_map(|pair| compose_gaps(pair, 0, 1, ring_depth))
            .collect();
        let step_gap_bytes = u32::as_bytes(&step_gaps);
        let step_gap_table = client.create_from_slice(step_gap_bytes);

        run_compose_models(
            client,
            models,
            &lag_gap_table,
            &self.lag_cameras,
            steps,
            centre_index,
            max_steps,
        );
        run_compose_models(client, models, &step_gap_table, &self.step_cameras, steps, 0, 1);
    }
}

/// The elements of the motion pass buffers a front with a `lookahead` frame look-ahead allocates.
///
/// A front that `reads_luma_motion` runs no pass, so it allocates only the gathered vectors it
/// refines.
pub(crate) fn motion_pass_sizes(
    client: &Client,
    width: u32,
    height: u32,
    temporal_radius: u32,
    lookahead: u32,
    reads_luma_motion: bool,
) -> Vec<BufferSize> {
    let align = StorageAlign::from_client(client);
    let grid = fine_motion_ctx(width, height, 0, align);
    let neighbours = gathered_neighbours(temporal_radius).map(u64::from);
    let gathered_vectors = neighbours.map(|neighbours| neighbours * u64::from(grid.mv_stride()));
    let gathered = gathered_vectors.map(|elements| ("gathered motion field", Some(elements)));
    let reading_vectors = u64::from(grid.mv_stride());
    let reading = ("look-ahead reading field", Some(reading_vectors));

    if reads_luma_motion {
        return gathered.into_iter().chain([reading]).collect();
    }

    let fine = PassGrid::for_level(width, height, &FINE);
    let reach = pass_reach(temporal_radius);
    let depth = ring_depth(temporal_radius, lookahead);
    let layout = RingLayout::new(&fine, reach, depth, align);
    let word = size_of::<u32>() as u64;
    let gathered_confidence = neighbours.map(|neighbours| neighbours * u64::from(grid.conf_stride()));
    let confidence = gathered_confidence.map(|elements| ("gathered confidence", Some(elements)));
    let plane = u64::from(width) * u64::from(height);
    let reading_confidence = u64::from(grid.conf_stride());

    let pass_buffers = [
        ("motion pass vectors", Some(layout.vector_bytes() / word)),
        ("motion pass offsets", Some(layout.vector_bytes() / word)),
        ("motion pass costs", Some(layout.cost_bytes() / word)),
        ("motion pass stats", Some(layout.stats_bytes() / word)),
        ("motion pass plane", Some(plane)),
    ];
    let reading_buffers = [
        reading,
        ("look-ahead reading confidence", Some(reading_confidence)),
    ];

    pass_buffers
        .into_iter()
        .chain(gathered)
        .chain(confidence)
        .chain(reading_buffers)
        .collect()
}

/// The motion pass a front runs itself, and the buffers only that pass reads.
struct OwnPass {
    pass: MotionPass,
    /// The single plane a frame is averaged into before the pass reads it.
    plane: Handle,
    /// Each neighbour's block confidence, laid out like the gathered vectors with one `f32` per
    /// block, absent on a front with no neighbours.
    confidence: Option<Handle>,
    /// Where each neighbour's lag sits in the pass ring, absent on a front with no neighbours.
    lag_table: Option<MirroredBuffer>,
    cameras: PassCameras,
    /// Where the lag a noise reading follows sits in the pass ring.
    reading_table: MirroredBuffer,
    /// The block confidence of the lag a noise reading follows, which the reading never reads.
    reading_confidence: Handle,
}

/// The shared motion pass of a front, and the per-neighbour fields its window reads.
///
/// Every frame the front takes is added to the pass. A centre's pass runs over a window of
/// `2 * reach + 1` frames, shifted inward at the stream's edges so it holds every member of the
/// front's own off-centre windows. It runs once the frames it searches have arrived, or once the
/// front needs its fields, with the frames there are.
///
/// The pass is built with the stream's first frame, so a front that reads the luma pass's fields
/// never builds one.
pub(crate) struct FramePass {
    /// The pass, absent until the first frame and on a front that reads the luma pass's fields.
    own: Option<OwnPass>,
    /// Whether the front reads the luma pass's fields instead of running a pass.
    reads_ring: bool,
    width: u32,
    height: u32,
    /// How many frames either side of a centre a centred pass window reaches.
    reach: u64,
    /// How many frames either side of a centre the front's own window reaches.
    radius: u64,
    /// The fine block grid the gathered fields use.
    pub(super) grid: MotionCtx,
    /// The frames the front's look-ahead holds past its window.
    lookahead: u64,
    /// Frames added since the stream started.
    added: u64,
    /// The copies of the stream's first frame added ahead of it, one per leading ring copy.
    lead: u64,
    /// The stream's own frames added, not counting the copies at either end.
    real: u64,
    /// The next centre whose pass has not run.
    next_centre: u64,
    /// Each neighbour's vectors on the fine grid, in window order, absent on a front with no
    /// neighbours.
    vectors: Option<Handle>,
    /// The vectors a look-ahead noise reading follows, one field on the fine grid.
    pub(super) reading_vectors: Handle,
    /// The camera model ring the centres' lags compose from, when the engine fits one.
    models: Option<ModelRing>,
}

impl FramePass {
    pub(super) fn new(
        client: &Client,
        width: u32,
        height: u32,
        temporal_radius: u32,
        lookahead: u32,
    ) -> Self {
        let reach = pass_reach(temporal_radius);
        let align = StorageAlign::from_client(client);
        let grid = fine_motion_ctx(width, height, 0, align);
        let neighbours = gathered_neighbours(temporal_radius);
        let vectors = neighbours.map(|neighbours| {
            let vector_bytes = u64::from(neighbours) * grid.mv_field_bytes_per_neighbour();
            client.empty(vector_bytes as usize)
        });
        let reading_bytes = grid.mv_field_bytes_per_neighbour();

        Self {
            own: None,
            reads_ring: false,
            width,
            height,
            reach: u64::from(reach),
            radius: u64::from(temporal_radius),
            grid,
            lookahead: u64::from(lookahead),
            added: 0,
            lead: 0,
            real: 0,
            next_centre: 0,
            vectors,
            reading_vectors: client.empty(reading_bytes as usize),
            models: None,
        }
    }

    /// Builds the front's own pass and its buffers.
    fn start(&mut self, client: &Client) -> Result<(), anyhow::Error> {
        let radius = self.radius as u32;
        let lookahead = self.lookahead as u32;
        let depth = ring_depth(radius, lookahead);
        let params = PassParams::default();
        let pass = MotionPass::new(client, self.width, self.height, radius, depth, params)?;

        let neighbours = gathered_neighbours(radius);
        let plane_bytes = (self.width * self.height) as usize * size_of::<f32>();

        let confidence = neighbours.map(|neighbours| {
            let confidence_bytes = u64::from(neighbours) * self.grid.confidence_bytes_per_neighbour();
            client.empty(confidence_bytes as usize)
        });
        let lag_table = neighbours.map(|neighbours| {
            let table = vec![0u32; (neighbours * GATHER_WORDS) as usize];
            let table_bytes = u32::as_bytes(&table);
            MirroredBuffer::new(client, table_bytes)
        });

        let cameras = PassCameras::new(client, self.reach as u32);

        let reading_entry = [0u32; GATHER_WORDS as usize];
        let reading_entry_bytes = u32::as_bytes(&reading_entry);
        let reading_table = MirroredBuffer::new(client, reading_entry_bytes);
        let reading_confidence_bytes = self.grid.confidence_bytes_per_neighbour();

        self.own = Some(OwnPass {
            pass,
            plane: client.empty(plane_bytes),
            confidence,
            lag_table,
            cameras,
            reading_table,
            reading_confidence: client.empty(reading_confidence_bytes as usize),
        });

        Ok(())
    }

    /// Each neighbour's gathered vectors, on a front with neighbours.
    fn gathered_vectors(&self) -> &Handle {
        self.vectors
            .as_ref()
            .expect("only a front with neighbours gathers their vectors")
    }

    /// Each neighbour's gathered confidence, on a front running its own pass with neighbours.
    fn gathered_confidence(&self) -> &Handle {
        self.own()
            .confidence
            .as_ref()
            .expect("only a front with neighbours gathers their confidence")
    }

    fn lag_table(&self) -> &MirroredBuffer {
        self.own()
            .lag_table
            .as_ref()
            .expect("only a front with neighbours gathers them")
    }

    fn own(&self) -> &OwnPass {
        self.own
            .as_ref()
            .expect("a front's own pass is built with its first frame")
    }

    fn own_mut(&mut self) -> &mut OwnPass {
        self.own
            .as_mut()
            .expect("a front's own pass is built with its first frame")
    }

    fn search(&self) -> &MotionPass {
        &self.own().pass
    }

    fn reset(&mut self) {
        if let Some(own) = self.own.as_mut() {
            own.pass.reset();
        }

        self.added = 0;
        self.lead = 0;
        self.real = 0;
        self.next_centre = 0;
    }

    /// The pass frame of stream frame `frame`.
    pub(super) fn pass_frame(&self, frame: u32) -> u64 {
        u64::from(frame) + self.lead
    }

    /// The stream frame pass frame `frame` holds, where a copy at either end holds the frame it
    /// copies.
    fn stream_frame(&self, frame: u64) -> u32 {
        let last_real = self.real.saturating_sub(1);
        let stream_frame = frame.saturating_sub(self.lead).min(last_real);

        stream_frame as u32
    }

    /// Composes the camera models of the window from `first` holding `frames` frames around `centre`.
    fn compose_cameras(&self, client: &Client, centre: u64, first: u64, frames: u32) {
        let Some(models) = self.models.as_ref() else {
            return;
        };

        // The models are fitted per stream frame, and a copy composes as no motion.
        let lag_frames: Vec<u32> = (first..first + u64::from(frames))
            .map(|frame| self.stream_frame(frame))
            .collect();
        let centre_index = (centre - first) as u32;

        let own = self.own();
        own.cameras
            .compose_frames(client, models, &lag_frames, centre_index);
    }

    /// The frame whose arrival lets the pass of `centre` run.
    ///
    /// It is the last frame the pass wants, or the last one the front holds when it gathers the
    /// centre's fields, if that comes sooner.
    fn ready_frame(&self, centre: u64) -> u64 {
        let gathered_last = centre.max(self.radius) + self.radius + self.lookahead;
        let wanted = wanted_last(centre, self.reach);

        wanted.min(gathered_last)
    }

    /// Runs the pass of `centre`, over the `2 * reach + 1` frames up to its wanted last frame, or up
    /// to the last frame added when that comes sooner.
    fn run_centre(&mut self, client: &Client, centre: u64) -> Result<(), anyhow::Error> {
        let (first, frames) = pass_window(centre, self.reach, self.added);

        self.compose_cameras(client, centre, first, frames);

        let own = self.own_mut();
        let window = WindowFrames {
            first,
            frames,
            lag_cameras: &own.cameras.lag_cameras,
            step_cameras: &own.cameras.step_cameras,
        };
        own.pass.run_centre(client, centre, &window)?;
        self.next_centre = centre + 1;

        Ok(())
    }

    /// The next centre whose pass has not run, when its frames have all arrived.
    fn ready_centre(&self) -> Option<u64> {
        let centre = self.next_centre;
        let ready = self.ready_frame(centre) < self.added;

        ready.then_some(centre)
    }

    /// The next centre whose pass has not run, when it is at most `last`.
    fn pending_centre(&self, last: u64) -> Option<u64> {
        let centre = self.next_centre;

        (centre <= last).then_some(centre)
    }

    /// Whether the pass of `centre` has run.
    pub(super) fn ran_centre(&self, centre: u64) -> bool {
        self.next_centre > centre
    }

    /// The ring offsets of lag `lag` of `centre`, as a live lag table entry.
    fn live_entry(&self, centre: u64, lag: i64) -> [u32; GATHER_WORDS as usize] {
        let ring = self.search().ring();
        let slot = ring.slot(centre);
        let lag = lag as i32;
        let word = size_of::<u32>();
        let vector_base = ring.vector_offset(slot, lag) / word;
        let cost_base = ring.cost_offset(slot, lag) / word;
        let stats_base = ring.stats_offset(slot, lag) / word;

        [vector_base as u32, cost_base as u32, stats_base as u32, 1]
    }

    /// The lag table entry of neighbour frame `neighbour` around `centre`.
    ///
    /// A neighbour outside the window of the centre's pass, such as the centre's own duplicate,
    /// gets no motion.
    fn lag_entry(&self, centre: u64, neighbour: u64) -> [u32; GATHER_WORDS as usize] {
        if !self.search().holds_lag(centre, neighbour) {
            return [0; GATHER_WORDS as usize];
        }

        let lag = neighbour as i64 - centre as i64;

        self.live_entry(centre, lag)
    }

    /// Copies the lags of `centre` into the per-neighbour fields, for neighbour frames `neighbours`.
    fn gather(&mut self, client: &Client, centre: u64, neighbours: &[u64]) {
        let table: Vec<u32> = neighbours
            .iter()
            .flat_map(|neighbour| self.lag_entry(centre, *neighbour))
            .collect();
        let table_bytes = u32::as_bytes(&table);
        let own = self.own_mut();
        let lag_table = own
            .lag_table
            .as_mut()
            .expect("only a front with neighbours gathers them");
        lag_table.update(client, table_bytes);

        let fields = GatherFields {
            table: self.lag_table().handle(),
            rows: neighbours.len() as u32,
            vectors: self.gathered_vectors(),
            confidence: self.gathered_confidence(),
        };
        self.launch_gather(client, &fields);
    }

    /// Copies lag `neighbour - centre` of `centre` into the reading vectors.
    ///
    /// The lag must be one the centre's pass searched.
    pub(super) fn gather_reading(
        &mut self,
        client: &Client,
        centre: u64,
        neighbour: u64,
    ) -> Result<(), anyhow::Error> {
        let holds_lag = self.search().holds_lag(centre, neighbour);
        anyhow::ensure!(
            holds_lag,
            "the pass of frame {centre} holds no motion to frame {neighbour}"
        );

        let lag = neighbour as i64 - centre as i64;
        let entry = self.live_entry(centre, lag);
        let entry_bytes = u32::as_bytes(&entry);
        let own = self.own_mut();
        own.reading_table.update(client, entry_bytes);

        let own = self.own();
        let fields = GatherFields {
            table: own.reading_table.handle(),
            rows: 1,
            vectors: &self.reading_vectors,
            confidence: &own.reading_confidence,
        };
        self.launch_gather(client, &fields);

        Ok(())
    }

    /// The pass ring, the ring slot of `centre` and every lag its pass holds, nearest first.
    pub(super) fn held_lags(&self, centre: u64) -> (&PassRing, u32, Vec<i32>) {
        let search = self.search();
        let ring = search.ring();
        let slot = ring.slot(centre);
        let reach = self.reach as i64;
        let held = (-reach..=reach)
            .filter(|lag| {
                let neighbour = centre as i64 + lag;
                neighbour >= 0 && search.holds_lag(centre, neighbour as u64)
            })
            .map(|lag| lag as i32)
            .collect();

        (ring, slot, held)
    }

    /// The pass's stats words for lag `neighbour - centre` of `centre`, whose cut word flags a pair
    /// across a scene cut.
    pub(super) fn reading_pair_stats(&self, centre: u64, neighbour: u64) -> Handle {
        let ring = self.search().ring();
        let slot = ring.slot(centre);
        let lag = (neighbour as i64 - centre as i64) as i32;
        let offset = ring.stats_offset(slot, lag) as u64;

        ring.stats.clone().offset_start(offset)
    }

    /// Launches [pass_gather_lags] into `fields`.
    fn launch_gather(&self, client: &Client, fields: &GatherFields<'_>) {
        let own = self.own();
        let ring = own.pass.ring();
        let blocks = self.grid.blocks_x * self.grid.blocks_y;
        let rows = fields.rows;
        let cubes = CubeCount::new_2d(blocks.div_ceil(GATHER_THREADS), rows);
        let dim = CubeDim::new_1d(GATHER_THREADS);
        let word = size_of::<u32>();
        let vector_len = ring.layout().vector_bytes() as usize / word;
        let cost_len = ring.layout().cost_bytes() as usize / word;
        let stats_len = ring.layout().stats_bytes() as usize / word;
        let table_len = (rows * GATHER_WORDS) as usize;
        let out_vector_len = (rows * self.grid.mv_stride()) as usize;
        let out_confidence_len = (rows * self.grid.conf_stride()) as usize;
        let table_handle = fields.table.clone();
        let recalc_k = own.pass.params().recalc_k;

        unsafe {
            let vectors = BufferArg::from_raw_parts(ring.vectors.clone(), vector_len);
            let costs = BufferArg::from_raw_parts(ring.costs.clone(), cost_len);
            let stats = BufferArg::from_raw_parts(ring.stats.clone(), stats_len);
            let table = BufferArg::from_raw_parts(table_handle, table_len);
            let out_vectors = BufferArg::from_raw_parts(fields.vectors.clone(), out_vector_len);
            let out_confidence = BufferArg::from_raw_parts(fields.confidence.clone(), out_confidence_len);

            pass_gather_lags::launch_unchecked(
                client,
                cubes,
                dim,
                vectors,
                costs,
                stats,
                table,
                out_vectors,
                out_confidence,
                recalc_k,
                blocks,
                self.grid.mv_stride(),
                self.grid.conf_stride(),
            );
        }
    }
}

/// The table and outputs of one [pass_gather_lags] launch.
struct GatherFields<'a> {
    /// The lag table, one entry per row.
    table: &'a Handle,
    /// The lags the table lists, one gather row each.
    rows: u32,
    /// The whole-pixel vectors, one field per row.
    vectors: &'a Handle,
    /// The match confidence, one field per row.
    confidence: &'a Handle,
}

/// Maps a centre's `fields` on the luma `grid` into `ring` for the chroma front of `centre_frame`.
///
/// The map places blocks on their step cells, as `grid` does. The pass measured each luma block 2
/// pixels before that, so every luma block a chroma block reads lies within 2 luma pixels of it.
fn share_pass_fields(
    client: &Client,
    fields: &PassFields,
    grid: &MotionCtx,
    ring: &LumaMotionRing,
    centre_frame: u32,
    count: u32,
) {
    let luma = FieldLayout::window(grid);
    let chroma = ring.window_layout();
    let subsampling = ring.subsampling();
    let chroma_vectors = ring.window_slot(centre_frame);
    map_luma_fields(
        client,
        &fields.vectors,
        luma,
        &chroma_vectors,
        chroma,
        subsampling,
        count,
    );

    let chroma_confidence = ring.confidence_slot(centre_frame);
    let luma_planes = ConfidencePlanes {
        planes: &fields.confidence,
        layout: luma,
        stride: grid.conf_stride(),
    };
    let chroma_planes = ConfidencePlanes {
        planes: &chroma_confidence,
        layout: chroma,
        stride: ring.confidence_stride(),
    };
    map_luma_confidence(client, luma_planes, chroma_planes, subsampling, count);
}

/// The fields a window reads from the shared motion pass.
pub(crate) struct PassFields {
    pub vectors: Handle,
    pub confidence: Handle,
}

impl NlmDenoiser {
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    #[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
    pub(crate) fn runs_own_pass_for_test(&self) -> bool {
        self.frame_pass.as_ref().is_some_and(|pass| pass.own.is_some())
    }

    pub(super) fn groups_on_motion_pass(&self) -> bool {
        self.frame_pass.is_some()
    }

    /// Whether the front reads the luma pass's fields from its ring instead of running a pass.
    pub(super) fn reads_pass_fields(&self) -> bool {
        self.frame_pass.as_ref().is_some_and(|pass| pass.reads_ring)
    }

    /// Composes the motion pass's camera models from `models`.
    fn set_pass_models(&mut self, models: ModelRing) {
        if let Some(pass) = self.frame_pass.as_mut() {
            pass.models = Some(models);
        }
    }

    /// Adds the stream frame `offset` values into `frames` to the motion pass and runs the centres
    /// it completes.
    ///
    /// A stream whose ring copies its first frame ahead of it adds the same copies to the pass
    /// first, so the pass sees the frames the ring holds.
    pub(super) fn feed_motion_pass(
        &mut self,
        frames: &Handle,
        frames_len: usize,
        offset: u32,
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

        // Counted before the frame is added, since adding it can run a centre whose camera
        // composition maps pass frames back to stream frames through `real`.
        pass.real += 1;

        let copies = if first { pass.lead + 1 } else { 1 };
        for _ in 0..copies {
            self.add_pass_frame(frames, frames_len, offset)?;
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

        let total_frames = self.params.total_frames() as usize;
        let channels = self.params.channels.count();
        let frame_len = self.width * self.height * channels;
        let input_len = total_frames * frame_len as usize;
        let offset = slot as u32 * frame_len;
        let input_buf = self.input_buf.clone();

        self.add_pass_frame(&input_buf, input_len, offset)
    }

    /// Adds one frame, at `offset` values into `frames`, to the front's own motion pass and runs
    /// the centres it completes.
    fn add_pass_frame(&mut self, frames: &Handle, frames_len: usize, offset: u32) -> anyhow::Result<()> {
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
        let cubes = CubeCount::new_1d(pixels.div_ceil(PLANE_THREADS));
        let dim = CubeDim::new_1d(PLANE_THREADS);

        unsafe {
            let source = BufferArg::from_raw_parts(frames.clone(), frames_len);
            let plane = BufferArg::from_raw_parts(plane.clone(), pixels as usize);

            pass_frame_plane::launch_unchecked(
                &self.client,
                cubes,
                dim,
                source,
                plane,
                offset,
                pixels,
                channels,
            );
        }

        let frame = pass.added;
        pass.own_mut().pass.add_frame(&self.client, frame, &plane);
        pass.added += 1;

        while let Some(centre) = self.frame_pass().ready_centre() {
            self.run_pass_centre(centre)?;
        }

        Ok(())
    }

    /// Runs the pass of every centre up to `last` that has not run, with the frames added so far.
    pub(super) fn run_pass_through(&mut self, last: u64) -> Result<(), anyhow::Error> {
        while let Some(centre) = self.frame_pass().pending_centre(last) {
            self.run_pass_centre(centre)?;
        }

        Ok(())
    }

    /// Runs the motion pass of `centre` in its own device span.
    fn run_pass_centre(&mut self, centre: u64) -> Result<(), anyhow::Error> {
        let client = self.client.clone();

        timed(&client, self, move |front| {
            let pass = front
                .frame_pass
                .as_mut()
                .expect("only a front on the motion pass runs it");
            pass.run_centre(&front.client, centre)
        })
    }

    pub(super) fn frame_pass(&self) -> &FramePass {
        self.frame_pass
            .as_ref()
            .expect("only a front on the motion pass reads along it")
    }

    /// Composes the motion pass's camera models from `motion`, and joins its luma motion ring.
    ///
    /// A front that reads the luma pass's fields runs no pass, so it takes no camera models and
    /// refines the fields on single-level pyramids of its own frames. It does nothing without
    /// motion compensation, and must be called before the first push. The pass follows a pan past
    /// its own search reach only from these camera models.
    pub(crate) fn set_shared_motion(&mut self, motion: SharedMotion) {
        if self.mc_ctx.is_none() {
            return;
        }

        if motion.reads_luma_motion() {
            self.read_luma_pass();
        } else {
            let models = motion.ring.clone();
            self.set_pass_models(models);
        }

        self.luma_motion = motion.luma_motion;
    }

    /// Reads the luma pass's fields from its ring instead of running a pass, and builds the
    /// single-level pyramids the refine of those fields matches on.
    fn read_luma_pass(&mut self) {
        if let Some(pass) = self.frame_pass.as_mut() {
            pass.reads_ring = true;
            pass.own = None;
        }

        let align = self.mapped_refine_ctx().align;
        let pyramid_pixels = pyramid_pixels_per_frame(self.width, self.height, 1, align);
        let frames = self.params.total_frames() as usize;
        let pyramid_bytes = pyramid_pixels * frames * size_of::<f32>();

        let input_pyramid = self.client.empty(pyramid_bytes);
        self.pyramid_input = Some(input_pyramid);
        if self.reference_buf.is_some() {
            let reference_pyramid = self.client.empty(pyramid_bytes);
            self.pyramid_reference = Some(reference_pyramid);
        }

        if let Some(lookahead) = self.lookahead.as_mut() {
            lookahead.keep_one_pyramid_level(&self.client, self.width, self.height, align);
        }
    }

    /// Gathers the pass fields of the window centred on logical position `center_t`.
    ///
    /// A front that reads the luma pass takes the fields the luma front mapped for the same centre,
    /// and one that writes them maps its own.
    pub(crate) fn gather_pass_fields(&mut self, center_t: u32) -> Result<PassFields, anyhow::Error> {
        let centre_slot = self.phys_frame(center_t as i32);
        let centre_frame = self.slot_frame(centre_slot);

        let reads_ring = self.reads_pass_fields();
        if let (true, Some(RingRole::Reader(ring))) = (reads_ring, self.luma_motion.as_ref()) {
            let Some(mapped) = ring.read_window(centre_frame) else {
                anyhow::bail!("the luma pass has not shared the motion of stream frame {centre_frame}");
            };

            let confidence = ring.confidence_slot(centre_frame);
            let client = self.client.clone();
            let vectors = timed(&client, self, move |front| {
                front.refine_mapped_fields(centre_slot, &mapped)
            });

            return Ok(PassFields { vectors, confidence });
        }

        let centre = self.slot_pass_frames[centre_slot as usize];
        let neighbours: Vec<u64> = self
            .window_neighbour_slots(center_t)
            .into_iter()
            .map(|slot| self.slot_pass_frames[slot as usize])
            .collect();

        self.run_pass_through(centre)?;

        let client = self.client.clone();
        let pass = self
            .frame_pass
            .as_mut()
            .expect("only a front on the motion pass gathers its fields");
        pass.gather(&client, centre, &neighbours);

        let fields = PassFields {
            vectors: pass.gathered_vectors().clone(),
            confidence: pass.gathered_confidence().clone(),
        };

        if let Some(RingRole::Writer(ring)) = self.luma_motion.as_ref() {
            let count = neighbours.len() as u32;
            share_pass_fields(&client, &fields, &pass.grid, ring, centre_frame, count);
        }

        Ok(fields)
    }

    /// Refines the luma pass's `mapped` fields by one sample around each vector on the front's own
    /// frames, and returns the refined fields.
    ///
    /// The window centres on ring slot `centre_slot`. The refine writes no confidence, since the
    /// front takes the luma pass's.
    fn refine_mapped_fields(&self, centre_slot: u32, mapped: &Handle) -> Handle {
        let pass = self
            .frame_pass
            .as_ref()
            .expect("only a front on the motion pass reads its fields");
        // The luma pass's fields sit on the pass's fine grid.
        let refine_ctx = self.mapped_refine_ctx();

        let frame_count = self.params.total_frames();
        let neighbours = frame_count - 1;
        let mv_len = neighbours as usize * refine_ctx.mv_stride() as usize;
        let vectors = pass.gathered_vectors();
        copy_words_into(&self.client, mapped, vectors, mv_len);

        let neighbour_slots = self.neighbour_slots_handle();
        let targets = MatchTargets {
            pyramid: self.window_pyramid(),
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
        );

        vectors.clone()
    }

    /// The motion pass's fine block grid the window's motion fields use.
    #[cfg_attr(not(test), expect(dead_code, reason = "CubeCL legacy removed in Wave 4"))]
    pub(crate) fn grouping_ctx(&self) -> &MotionCtx {
        let pass = self
            .frame_pass
            .as_ref()
            .expect("only a front on the motion pass has a block grid");

        &pass.grid
    }

    pub(super) fn reset_motion_pass(&mut self) {
        if let Some(pass) = self.frame_pass.as_mut() {
            pass.reset();
        }
    }
}
