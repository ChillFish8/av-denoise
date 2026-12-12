use crate::engine::BufferSize;
use crate::engine::align::StorageAlign;
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, MirroredBuffer, WORD_BYTES};
use crate::motion::global::compose::run_compose_models;
use crate::motion::pass::PassRingBuffers;
use crate::motion::pass::constants::GATHER_WORDS;
use crate::motion::pass::gather::{
    Gather,
    GatherShape,
    GatherSubpixel,
    launch_gather,
    launch_gather_subpixel,
};
use crate::motion::pass::grid::{PassGrid, fine_motion_ctx};
use crate::motion::pass::params::{FINE, PassParams};
use crate::motion::pass::ring::{PAIR_STATS_WORDS, RingLayout, pass_reach};
use crate::motion::pass::run::{MotionPass, WindowFrames};
use crate::motion::shared::ModelRing;
use crate::motion::{AFFINE_WORDS, MotionCtx, compose_gaps};
use crate::noise::state::resolve_cube_threads;
use crate::tune::KernelSelector;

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
fn wanted_last(centre: u64, reach: u64) -> u64 {
    centre.max(reach) + reach
}

/// The first frame and frame count of the window the pass of `centre` runs over, once `added`
/// frames have arrived.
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
    pub(crate) lag_cameras: GpuBuffer,
    /// One model per adjacent pair of the window.
    pub(crate) step_cameras: GpuBuffer,
    /// Persistent gap table for composing lag cameras.
    lag_gap_table: GpuBuffer,
    /// Persistent gap table for composing step cameras.
    step_gap_table: GpuBuffer,
    max_steps: u32,
}

impl PassCameras {
    /// Cameras that start as no motion, which a window without composed models keeps.
    pub(crate) fn new(client: &GpuClient, reach: u32) -> Result<Self, GpuError> {
        let max_steps = 2 * reach;
        let cameras: Vec<f32> = (0..max_steps).flat_map(|_| IDENTITY_AFFINE).collect();
        let lag_cameras = client.upload(&cameras)?;
        let step_cameras = client.upload(&cameras)?;
        let lag_gap_bytes = u64::from(max_steps) * u64::from(max_steps) * WORD_BYTES;
        let step_gap_bytes = u64::from(max_steps) * WORD_BYTES;
        let lag_gap_table = client.alloc(lag_gap_bytes)?;
        let step_gap_table = client.alloc(step_gap_bytes)?;

        Ok(Self {
            lag_cameras,
            step_cameras,
            lag_gap_table,
            step_gap_table,
            max_steps,
        })
    }

    /// Composes the models from `models` for a window holding stream frames `lag_frames`, whose
    /// centre sits at `centre_index`.
    pub(crate) fn compose_frames(
        &self,
        client: &GpuClient,
        models: &ModelRing,
        lag_frames: &[u32],
        centre_index: u32,
    ) -> Result<(), GpuError> {
        let frames = lag_frames.len() as u32;
        let steps = frames.saturating_sub(1);
        if steps == 0 {
            return Ok(());
        }

        let max_steps = self.max_steps;
        let ring_depth = models.depth();
        let lag_gaps = compose_gaps(lag_frames, centre_index as usize, max_steps as usize, ring_depth);
        client.write_small(&self.lag_gap_table, &lag_gaps)?;

        let step_gaps: Vec<u32> = lag_frames
            .windows(2)
            .flat_map(|pair| compose_gaps(pair, 0, 1, ring_depth))
            .collect();
        client.write_small(&self.step_gap_table, &step_gaps)?;

        run_compose_models(
            client,
            models.buffer(),
            &self.lag_gap_table,
            &self.lag_cameras,
            steps,
            centre_index,
            max_steps,
        )?;
        run_compose_models(
            client,
            models.buffer(),
            &self.step_gap_table,
            &self.step_cameras,
            steps,
            0,
            1,
        )
    }
}

/// The elements of the motion pass buffers a front with a `lookahead` frame look-ahead allocates.
pub(crate) fn motion_pass_sizes(
    client: &GpuClient,
    width: u32,
    height: u32,
    temporal_radius: u32,
    lookahead: u32,
    reads_luma_motion: bool,
) -> Vec<BufferSize> {
    let align = StorageAlign::from_gpu_client(client);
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
    let gathered_confidence = neighbours.map(|neighbours| neighbours * u64::from(grid.conf_stride()));
    let confidence = gathered_confidence.map(|elements| ("gathered confidence", Some(elements)));
    let plane = u64::from(width) * u64::from(height);
    let reading_confidence = u64::from(grid.conf_stride());

    let pass_buffers = [
        ("motion pass vectors", Some(layout.vector_bytes() / WORD_BYTES)),
        ("motion pass offsets", Some(layout.vector_bytes() / WORD_BYTES)),
        ("motion pass costs", Some(layout.cost_bytes() / WORD_BYTES)),
        ("motion pass stats", Some(layout.stats_bytes() / WORD_BYTES)),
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
pub(super) struct GpuOwnPass {
    pub(super) pass: MotionPass,
    recalc_k: f32,
    /// The single plane a frame is averaged into before the pass reads it.
    pub(super) plane: GpuBuffer,
    /// Each neighbour's block confidence, absent on a front with no neighbours.
    confidence: Option<GpuBuffer>,
    /// Where each neighbour's lag sits in the pass ring, absent on a front with no neighbours.
    lag_table: Option<MirroredBuffer>,
    cameras: PassCameras,
    /// Where the lag a noise reading follows sits in the pass ring.
    reading_table: MirroredBuffer,
    /// The block confidence of the lag a noise reading follows, which the reading never reads.
    reading_confidence: GpuBuffer,
    /// The pair stats copied out for the active reading pair.
    reading_pair_stats: GpuBuffer,
}

/// The shared motion pass of a front, and the per-neighbour fields its window reads.
pub(crate) struct FramePass {
    /// The pass, absent until the first frame and on a front that reads the luma pass's fields.
    pub(super) own: Option<GpuOwnPass>,
    /// Whether the front reads the luma pass's fields instead of running a pass.
    pub(super) reads_ring: bool,
    width: u32,
    height: u32,
    /// How many frames either side of a centre a centred pass window reaches.
    reach: u64,
    /// How many frames either side of a centre the front's own window reaches.
    pub(super) radius: u64,
    /// The fine block grid the gathered fields use.
    pub(super) grid: MotionCtx,
    /// The frames the front's look-ahead holds past its window.
    lookahead: u64,
    /// Frames added since the stream started.
    pub(super) added: u64,
    /// The copies of the stream's first frame added ahead of it, one per leading ring copy.
    pub(super) lead: u64,
    /// The stream's own frames added, not counting the copies at either end.
    pub(super) real: u64,
    /// The next centre whose pass has not run.
    next_centre: u64,
    /// Each neighbour's vectors on the fine grid, in window order, absent on a front with no
    /// neighbours.
    vectors: Option<GpuBuffer>,
    /// Each neighbour's sub-pixel vectors on the fine grid, in window order, allocated when
    /// sub-pixel fields are enabled.
    subpixel: Option<GpuBuffer>,
    /// The vectors a look-ahead noise reading follows, one field on the fine grid.
    pub(super) reading_vectors: GpuBuffer,
    /// The camera model ring the centres' lags compose from, when the engine fits one.
    pub(super) models: Option<ModelRing>,
}

impl FramePass {
    pub(super) fn new(
        client: &GpuClient,
        width: u32,
        height: u32,
        temporal_radius: u32,
        lookahead: u32,
    ) -> Result<Self, GpuError> {
        let reach = pass_reach(temporal_radius);
        let align = StorageAlign::from_gpu_client(client);
        let grid = fine_motion_ctx(width, height, 0, align);
        let neighbours = gathered_neighbours(temporal_radius);
        let vectors = match neighbours {
            Some(count) => {
                let vector_bytes = u64::from(count) * grid.mv_field_bytes_per_neighbour();
                let buffer = client.alloc(vector_bytes)?;
                Some(buffer)
            },
            None => None,
        };
        let reading_bytes = grid.mv_field_bytes_per_neighbour();
        let reading_vectors = client.alloc(reading_bytes)?;

        Ok(Self {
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
            subpixel: None,
            reading_vectors,
            models: None,
        })
    }

    /// Allocates or releases the per-neighbour sub-pixel motion field buffer.
    pub(super) fn set_subpixel(&mut self, client: &GpuClient, enabled: bool) -> Result<(), GpuError> {
        if !enabled {
            self.subpixel = None;
            return Ok(());
        }

        if self.subpixel.is_some() {
            return Ok(());
        }

        let Some(count) = gathered_neighbours(self.radius as u32) else {
            return Ok(());
        };

        let vector_bytes = u64::from(count) * self.grid.mv_field_bytes_per_neighbour();
        let buffer = client.alloc(vector_bytes)?;
        self.subpixel = Some(buffer);

        Ok(())
    }

    /// Builds the front's own pass and its buffers.
    pub(super) fn start(&mut self, client: &GpuClient) -> Result<(), anyhow::Error> {
        let radius = self.radius as u32;
        let lookahead = self.lookahead as u32;
        let depth = ring_depth(radius, lookahead);
        let params = PassParams::default();
        let recalc_k = params.recalc_k;
        let cube_threads = resolve_cube_threads(client);
        let pass = MotionPass::new(
            client,
            self.width,
            self.height,
            radius,
            depth,
            params,
            cube_threads,
        )?;

        let neighbours = gathered_neighbours(radius);
        let plane_bytes = u64::from(self.width) * u64::from(self.height) * WORD_BYTES;

        let confidence = match neighbours {
            Some(count) => {
                let confidence_bytes = u64::from(count) * self.grid.confidence_bytes_per_neighbour();
                let buffer = client.alloc(confidence_bytes)?;
                Some(buffer)
            },
            None => None,
        };
        let lag_table = match neighbours {
            Some(count) => {
                let table = vec![0u32; (count * GATHER_WORDS) as usize];
                let table_bytes = bytemuck::cast_slice(&table);
                let mirrored = MirroredBuffer::new(client, table_bytes)?;
                Some(mirrored)
            },
            None => None,
        };

        let cameras = PassCameras::new(client, self.reach as u32)?;

        let reading_entry = [0u32; GATHER_WORDS as usize];
        let reading_entry_bytes = bytemuck::cast_slice(&reading_entry);
        let reading_table = MirroredBuffer::new(client, reading_entry_bytes)?;
        let reading_confidence_bytes = self.grid.confidence_bytes_per_neighbour();
        let reading_confidence = client.alloc(reading_confidence_bytes)?;
        let reading_pair_stats = client.alloc(PAIR_STATS_WORDS * WORD_BYTES)?;
        let plane = client.alloc(plane_bytes)?;

        self.own = Some(GpuOwnPass {
            pass,
            recalc_k,
            plane,
            confidence,
            lag_table,
            cameras,
            reading_table,
            reading_confidence,
            reading_pair_stats,
        });

        Ok(())
    }

    /// Each neighbour's gathered vectors, on a front with neighbours.
    pub(super) fn gathered_vectors(&self) -> &GpuBuffer {
        self.vectors
            .as_ref()
            .expect("only a front with neighbours gathers their vectors")
    }

    /// Each neighbour's gathered sub-pixel vectors, when enabled.
    pub(super) fn gathered_subpixel(&self) -> Option<&GpuBuffer> {
        self.subpixel.as_ref()
    }

    /// Each neighbour's gathered confidence, on a front running its own pass with neighbours.
    pub(super) fn gathered_confidence(&self) -> &GpuBuffer {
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

    pub(super) fn own(&self) -> &GpuOwnPass {
        self.own
            .as_ref()
            .expect("a front's own pass is built with its first frame")
    }

    pub(super) fn own_mut(&mut self) -> &mut GpuOwnPass {
        self.own
            .as_mut()
            .expect("a front's own pass is built with its first frame")
    }

    fn search(&self) -> &MotionPass {
        &self.own().pass
    }

    pub(super) fn reset(&mut self) {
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

    /// The stream frame pass frame `frame` holds.
    fn stream_frame(&self, frame: u64) -> u32 {
        let last_real = self.real.saturating_sub(1);
        let stream_frame = frame.saturating_sub(self.lead).min(last_real);

        stream_frame as u32
    }

    /// Composes the camera models of the window from `first` holding `frames` frames around
    /// `centre`.
    fn compose_cameras(
        &self,
        client: &GpuClient,
        centre: u64,
        first: u64,
        frames: u32,
    ) -> Result<(), GpuError> {
        let Some(models) = self.models.as_ref() else {
            return Ok(());
        };

        let lag_frames: Vec<u32> = (first..first + u64::from(frames))
            .map(|frame| self.stream_frame(frame))
            .collect();
        let centre_index = (centre - first) as u32;

        let own = self.own();
        own.cameras
            .compose_frames(client, models, &lag_frames, centre_index)
    }

    /// The frame whose arrival lets the pass of `centre` run.
    fn ready_frame(&self, centre: u64) -> u64 {
        let gathered_last = centre.max(self.radius) + self.radius + self.lookahead;
        let wanted = wanted_last(centre, self.reach);

        wanted.min(gathered_last)
    }

    /// Runs the pass of `centre`, over the `2 * reach + 1` frames up to its wanted last frame,
    /// or up to the last frame added when that comes sooner.
    pub(super) fn run_centre(
        &mut self,
        client: &GpuClient,
        kernels: &KernelSelector,
        centre: u64,
    ) -> Result<(), anyhow::Error> {
        let (first, frames) = pass_window(centre, self.reach, self.added);

        self.compose_cameras(client, centre, first, frames)?;

        let own = self.own_mut();
        let window = WindowFrames {
            first,
            frames,
            lag_cameras: &own.cameras.lag_cameras,
            step_cameras: &own.cameras.step_cameras,
        };
        own.pass
            .run_centre_with_kernels(client, Some(kernels), centre, &window)?;
        self.next_centre = centre + 1;

        Ok(())
    }

    /// The next centre whose pass has not run, when its frames have all arrived.
    pub(super) fn ready_centre(&self) -> Option<u64> {
        let centre = self.next_centre;
        let ready = self.ready_frame(centre) < self.added;

        ready.then_some(centre)
    }

    /// The next centre whose pass has not run, when it is at most `last`.
    pub(super) fn pending_centre(&self, last: u64) -> Option<u64> {
        let centre = self.next_centre;

        (centre <= last).then_some(centre)
    }

    /// Whether the pass of `centre` has run.
    pub(super) fn ran_centre(&self, centre: u64) -> bool {
        self.next_centre > centre
    }

    /// The ring offsets of lag `lag` of `centre`, as a live lag table entry.
    fn live_entry(&self, centre: u64, lag: i64) -> [u32; GATHER_WORDS as usize] {
        let search = self.search();
        let ring = search.ring();
        let slot = search.ring_slot(centre);
        let lag = lag as i32;
        let word = size_of::<u32>();
        let vector_base = ring.layout.vector_offset(slot, lag) / word;
        let cost_base = ring.layout.cost_offset(slot, lag) / word;
        let stats_base = ring.layout.stats_offset(slot, lag) / word;

        [vector_base as u32, cost_base as u32, stats_base as u32, 1]
    }

    /// The lag table entry of neighbour frame `neighbour` around `centre`.
    fn lag_entry(&self, centre: u64, neighbour: u64) -> [u32; GATHER_WORDS as usize] {
        if !self.search().holds_lag(centre, neighbour) {
            return [0; GATHER_WORDS as usize];
        }

        let lag = neighbour as i64 - centre as i64;

        self.live_entry(centre, lag)
    }

    /// Copies the lags of `centre` into the per-neighbour fields, for neighbour frames
    /// `neighbours`.
    pub(super) fn gather(
        &mut self,
        client: &GpuClient,
        centre: u64,
        neighbours: &[u64],
    ) -> Result<(), GpuError> {
        let table: Vec<u32> = neighbours
            .iter()
            .flat_map(|neighbour| self.lag_entry(centre, *neighbour))
            .collect();
        let table_bytes = bytemuck::cast_slice(&table);
        let own = self.own_mut();
        let lag_table = own
            .lag_table
            .as_mut()
            .expect("only a front with neighbours gathers them");
        lag_table.update(client, table_bytes)?;

        let rows = neighbours.len() as u32;
        self.launch_gather_into(
            client,
            self.lag_table().buffer(),
            rows,
            self.gathered_vectors(),
            self.gathered_confidence(),
        )?;

        if let Some(out_subpixel) = self.subpixel.as_ref() {
            self.launch_gather_subpixel_into(client, self.lag_table().buffer(), rows, out_subpixel)?;
        }

        Ok(())
    }

    /// Copies lag `neighbour - centre` of `centre` into the reading vectors.
    pub(super) fn gather_reading(
        &mut self,
        client: &GpuClient,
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
        let entry_bytes = bytemuck::cast_slice(&entry);
        let own = self.own_mut();
        own.reading_table.update(client, entry_bytes)?;

        let own = self.own();
        self.launch_gather_into(
            client,
            own.reading_table.buffer(),
            1,
            &self.reading_vectors,
            &own.reading_confidence,
        )?;

        Ok(())
    }

    /// The pass ring buffers, the ring slot of `centre` and every lag its pass holds.
    pub(super) fn held_lags(&self, centre: u64) -> (PassRingBuffers<'_>, u32, Vec<i32>) {
        let search = self.search();
        let ring = search.ring();
        let slot = search.ring_slot(centre);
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

    /// The pass's stats range for lag `neighbour - centre` of `centre`.
    pub(super) fn reading_pair_stats_range(&self, centre: u64, neighbour: u64) -> BufferRange<'_> {
        let search = self.search();
        let ring = search.ring();
        let slot = search.ring_slot(centre);
        let lag = (neighbour as i64 - centre as i64) as i32;
        let offset = ring.layout.stats_offset(slot, lag) as u64;
        let bytes = PAIR_STATS_WORDS * WORD_BYTES;

        ring.stats.range(offset, bytes)
    }

    /// Copies the pass's stats words for lag `neighbour - centre` into the reading stats buffer.
    pub(super) fn copy_reading_pair_stats(
        &self,
        client: &GpuClient,
        centre: u64,
        neighbour: u64,
    ) -> Result<GpuBuffer, GpuError> {
        let source = self.reading_pair_stats_range(centre, neighbour);
        let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;
        let dst = &self.own().reading_pair_stats;
        let target = dst.range(0, stats_bytes);
        client.copy_range(source, target)?;

        Ok(dst.clone())
    }

    fn launch_gather_into(
        &self,
        client: &GpuClient,
        table: &GpuBuffer,
        rows: u32,
        out_vectors: &GpuBuffer,
        out_confidence: &GpuBuffer,
    ) -> Result<(), GpuError> {
        let own = self.own();
        let ring = own.pass.ring();
        let gather = Gather {
            vectors: ring.vectors,
            costs: ring.costs,
            stats: ring.stats,
            table,
            rows,
            out_vectors,
            out_confidence,
        };
        let shape = GatherShape::of_grid(&self.grid);

        launch_gather(client, &gather, shape, own.recalc_k)
    }

    fn launch_gather_subpixel_into(
        &self,
        client: &GpuClient,
        table: &GpuBuffer,
        rows: u32,
        out_subpixel: &GpuBuffer,
    ) -> Result<(), GpuError> {
        let own = self.own();
        let ring = own.pass.ring();
        let gather = GatherSubpixel {
            vectors: ring.vectors,
            offsets: ring.offsets,
            table,
            rows,
            out_subpixel,
        };
        let shape = GatherShape::of_grid(&self.grid);

        launch_gather_subpixel(client, &gather, shape)
    }
}
