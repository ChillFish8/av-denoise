use crate::engine::BufferSize;
use crate::engine::align::StorageAlign;
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::MotionCtx;
use crate::motion::flow::compose::{ComposeScratch, ComposedSceneLags};
use crate::motion::flow::params::FlowParams;
use crate::motion::flow::ring::{BackwardFlow, FlowRingBuffers};
use crate::motion::flow::run::FlowPass;
use crate::motion::pass::grid::{PassGrid, fine_motion_ctx};
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::{PAIR_STATS_WORDS, pass_reach};

/// Extra pair slots kept beyond the active window and lookahead so `±2` scene lags stay resident.
const FLOW_RING_MARGIN: u32 = 4;

/// The adjacent-pair slots the flow ring of a front holds.
pub(crate) fn ring_depth(temporal_radius: u32, lookahead: u32) -> u32 {
    2 * pass_reach(temporal_radius) + lookahead + FLOW_RING_MARGIN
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
#[cfg(any(test, feature = "bench-api"))]
pub(crate) fn pass_window(centre: u64, reach: u64, added: u64) -> (u64, u32) {
    let wanted = wanted_last(centre, reach);
    let last = wanted.min(added - 1);
    let first = last.saturating_sub(2 * reach);
    let frames = (last + 1 - first) as u32;

    (first, frames)
}

/// The elements of the motion pass buffers a front with a `lookahead` frame look-ahead allocates.
pub(crate) fn motion_pass_sizes(
    client: &GpuClient,
    width: u32,
    height: u32,
    temporal_radius: u32,
    lookahead: u32,
    reads_luma_motion: bool,
    chroma_assisted: bool,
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
    let depth = ring_depth(temporal_radius, lookahead);
    let flow_words = FlowPass::memory_bytes(width, height, depth, chroma_assisted, align) / WORD_BYTES;
    let scene_words = ComposedSceneLags::memory_bytes(&fine, align) / WORD_BYTES;
    let gathered_confidence = neighbours.map(|neighbours| neighbours * u64::from(grid.conf_stride()));
    let confidence = gathered_confidence.map(|elements| ("gathered confidence", Some(elements)));
    let plane = u64::from(width) * u64::from(height);
    let reading_confidence = u64::from(grid.conf_stride());

    let pass_buffers = [
        ("motion pass vectors", Some(flow_words)),
        ("motion pass stats", Some(scene_words)),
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

/// The [FlowPass] a front runs itself, and the buffers only that pass reads.
pub(super) struct GpuOwnPass {
    pub(super) pass: FlowPass,
    /// The single plane a frame is averaged into before the pass reads it.
    pub(super) plane: GpuBuffer,
    /// Each neighbour's block confidence, absent on a front with no neighbours.
    confidence: Option<GpuBuffer>,
    /// Depth-1, span-4 composed lag scratch for `scene_cell_readings` (`±1, ±2`).
    pub(super) scene_lags: ComposedSceneLags,
    /// Direct 1-step backward flow buffer, allocated when backward flow is enabled.
    pub(super) backward_flow: Option<BackwardFlow>,
    /// The block confidence of the lag a noise reading follows.
    reading_confidence: GpuBuffer,
    /// The pair stats copied out for the active reading pair.
    reading_pair_stats: GpuBuffer,
}

/// The shared motion pass of a front, and the per-neighbour fields its window reads.
pub(crate) struct FramePass {
    /// The pass, absent until the first frame and on a front that reads the luma pass's fields.
    pub(super) own: Option<GpuOwnPass>,
    /// Lazy depth-1, span-4 scratch for chroma `RingRole::Reader` scene composition.
    pub(super) chroma_scene_lags: Option<(ComposedSceneLags, ComposeScratch)>,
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
    /// The next pass centre not yet recorded into `LumaMotionRing`.
    next_recorded_centre: u64,
    /// Whether Stage 3 IC sub-pixel polish is enabled on `FlowPass`.
    ic_subpixel: bool,
    /// Whether this pass allocates and populates its own `BackwardFlow`.
    needs_backward_flow: bool,
    /// Whether `FlowPass` allocates and consumes coarse chroma guide pyramids.
    pub(super) chroma_assisted: bool,
    /// Each neighbour's vectors on the fine grid, in window order, absent on a front with no
    /// neighbours.
    vectors: Option<GpuBuffer>,
    /// Each neighbour's sub-pixel vectors on the fine grid, in window order, allocated when
    /// sub-pixel fields are enabled.
    subpixel: Option<GpuBuffer>,
    /// The vectors a look-ahead noise reading follows, one field on the fine grid.
    pub(super) reading_vectors: GpuBuffer,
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
            chroma_scene_lags: None,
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
            next_recorded_centre: 0,
            ic_subpixel: true,
            needs_backward_flow: false,
            chroma_assisted: false,
            vectors,
            subpixel: None,
            reading_vectors,
        })
    }

    /// Allocates or releases the per-neighbour `2R` sub-pixel motion field buffer.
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

    /// Sets whether Stage 3 IC sub-pixel polish runs inside [FlowPass].
    pub(super) fn set_ic_subpixel(&mut self, enabled: bool) {
        self.ic_subpixel = enabled;
        if let Some(own) = self.own.as_mut() {
            own.pass.set_subpixel(enabled);
        }
    }

    /// Sets whether [FlowPass] allocates and uses coarse chroma pyramids.
    pub(super) fn set_chroma_assisted(&mut self, enabled: bool) {
        self.chroma_assisted = enabled;
    }

    /// Allocates or releases the 1-step [BackwardFlow] buffer on this pass.
    pub(super) fn set_backward_flow(&mut self, client: &GpuClient, enabled: bool) -> Result<(), GpuError> {
        self.needs_backward_flow = enabled;
        if let Some(own) = self.own.as_mut() {
            if enabled && own.backward_flow.is_none() {
                own.backward_flow = Some(BackwardFlow::allocate(client, &self.grid)?);
            } else if !enabled {
                own.backward_flow = None;
            }
        }

        Ok(())
    }

    /// Builds the front's own [FlowPass] and its buffers.
    pub(super) fn start(&mut self, client: &GpuClient) -> Result<(), anyhow::Error> {
        let radius = self.radius as u32;
        let lookahead = self.lookahead as u32;
        let depth = ring_depth(radius, lookahead);
        let align = StorageAlign::from_gpu_client(client);
        let mut pass = FlowPass::new_with_chroma(
            client,
            self.width,
            self.height,
            radius,
            depth,
            FlowParams::default(),
            self.chroma_assisted,
        )?;
        pass.set_subpixel(self.ic_subpixel);

        let neighbours = gathered_neighbours(radius);
        let plane_bytes = u64::from(self.width) * u64::from(self.height) * WORD_BYTES;
        let fine_grid = PassGrid::for_level(self.width, self.height, &FINE);

        let confidence = match neighbours {
            Some(count) => {
                let confidence_bytes = u64::from(count) * self.grid.confidence_bytes_per_neighbour();
                let buffer = client.alloc(confidence_bytes)?;
                Some(buffer)
            },
            None => None,
        };

        let scene_lags = ComposedSceneLags::new(client, &fine_grid, align)?;
        let backward_flow = if self.needs_backward_flow {
            Some(BackwardFlow::allocate(client, &self.grid)?)
        } else {
            None
        };
        let reading_confidence = client.alloc(self.grid.confidence_bytes_per_neighbour())?;
        let reading_pair_stats = client.alloc(PAIR_STATS_WORDS * WORD_BYTES)?;
        let plane = client.alloc(plane_bytes)?;

        self.own = Some(GpuOwnPass {
            pass,
            plane,
            confidence,
            scene_lags,
            backward_flow,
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

    pub(super) fn reset(&mut self, client: &GpuClient) {
        if let Some(own) = self.own.as_mut() {
            let _ = own.pass.reset(client);
        }

        self.added = 0;
        self.lead = 0;
        self.real = 0;
        self.next_recorded_centre = 0;
    }

    /// The pass frame of stream frame `frame`.
    pub(super) fn pass_frame(&self, frame: u32) -> u64 {
        u64::from(frame) + self.lead
    }

    /// The frame whose arrival lets the pass of `centre` be considered ready for reading.
    pub(super) fn ready_frame(&self, centre: u64) -> u64 {
        let gathered_last = centre.max(self.radius) + self.radius + self.lookahead;
        let wanted = wanted_last(centre, self.reach);

        wanted.min(gathered_last)
    }

    /// The next centre not yet recorded into `LumaMotionRing` whose ready frame has arrived.
    pub(super) fn next_ready_to_record(&self) -> Option<u64> {
        let centre = self.next_recorded_centre;
        (self.ready_frame(centre) < self.added).then_some(centre)
    }

    /// The next centre not yet recorded into `LumaMotionRing`, up to `last`.
    pub(super) fn next_pending_to_record(&self, last: u64) -> Option<u64> {
        let centre = self.next_recorded_centre;
        (centre <= last).then_some(centre)
    }

    /// Marks `centre` as recorded into `LumaMotionRing`.
    pub(super) fn mark_recorded(&mut self, centre: u64) {
        self.next_recorded_centre = self.next_recorded_centre.max(centre + 1);
    }

    /// Whether `centre`'s required horizon frames have been added to `FlowPass`.
    pub(super) fn centre_ready(&self, centre: u64) -> bool {
        self.added > self.ready_frame(centre)
    }

    /// Composes `neighbours` relative to `centre` into the gathered per-neighbour fields.
    pub(super) fn gather(
        &mut self,
        client: &GpuClient,
        centre: u64,
        neighbours: &[u64],
    ) -> Result<(), GpuError> {
        let grid = self.grid.clone();
        let out_vectors = self
            .vectors
            .as_ref()
            .expect("only a front with neighbours gathers their vectors")
            .clone();
        let out_subpixel = self.subpixel.clone();
        let own = self.own_mut();
        let out_confidence = own
            .confidence
            .as_ref()
            .expect("only a front with neighbours gathers their confidence")
            .clone();

        own.pass.compose_window(
            client,
            centre,
            neighbours,
            &grid,
            &out_vectors,
            &out_confidence,
            out_subpixel.as_ref(),
        )
    }

    /// Composes lag `neighbour - centre` of `centre` into `reading_vectors` and copies its stats
    /// into `reading_pair_stats`.
    pub(super) fn gather_reading(
        &mut self,
        client: &GpuClient,
        centre: u64,
        neighbour: u64,
    ) -> Result<GpuBuffer, anyhow::Error> {
        let lag = (neighbour as i64 - centre as i64) as i32;
        let grid = self.grid.clone();
        let reading_vectors = self.reading_vectors.clone();
        let own = self.own_mut();

        own.pass.compose_window(
            client,
            centre,
            &[neighbour],
            &grid,
            &reading_vectors,
            &own.reading_confidence,
            None,
        )?;
        own.pass
            .compose_scene_lags(client, centre, &[lag], &own.scene_lags)?;

        let stats_offset = own.scene_lags.layout.stats_offset(0, lag) as u64;
        let stats_bytes = PAIR_STATS_WORDS * WORD_BYTES;
        client.copy_range(
            own.scene_lags.stats.range(stats_offset, stats_bytes),
            own.reading_pair_stats.range(0, stats_bytes),
        )?;

        Ok(own.reading_pair_stats.clone())
    }

    /// Returns the held lags in `[-reach..=reach]` whose pair chains are resident in `FlowPass`.
    pub(super) fn held_lags(&self, centre: u64) -> Vec<i32> {
        let pass = &self.own().pass;
        let reach = self.reach as i64;
        let mut held = Vec::new();
        for lag in -reach..=reach {
            if lag == 0 {
                continue;
            }
            let target = centre as i64 + lag;
            if target < 0 || target as u64 >= self.added {
                continue;
            }
            let resident = if lag > 0 {
                (1..=lag as u64).all(|step| pass.holds_pair(centre + step))
            } else {
                let steps = lag.unsigned_abs();
                (0..steps).all(|step| {
                    centre
                        .checked_sub(step)
                        .is_some_and(|pf| pf > 0 && pass.holds_pair(pf))
                })
            };
            if resident {
                held.push(lag as i32);
            }
        }

        held
    }

    /// Collects `(pair_frame, slot)` mappings for every adjacent pair needed by `centre`'s `held`
    /// scene lags (`±1, ±2`).
    pub(super) fn scene_pair_slots(&self, centre: u64) -> (FlowRingBuffers<'_>, Vec<(u64, u32)>) {
        let pass = &self.own().pass;
        let mut pairs = Vec::with_capacity(6);
        let first = centre.saturating_sub(2).max(1);
        let last = centre + 2;
        for pf in first..=last {
            if let Some(slot) = pass.pair_slot(pf) {
                pairs.push((pf, slot));
            }
        }

        (pass.pair_ring(), pairs)
    }

    /// Composes `held` scene lags (`±1, ±2`) of `centre` into `own.scene_lags`.
    pub(super) fn compose_scene_lags(
        &mut self,
        client: &GpuClient,
        centre: u64,
        held: &[i32],
    ) -> Result<(), GpuError> {
        let scene_lags: Vec<i32> = held
            .iter()
            .copied()
            .filter(|&lag| lag != 0 && lag.unsigned_abs() <= 2)
            .collect();
        let own = self.own_mut();
        own.pass
            .compose_scene_lags(client, centre, &scene_lags, &own.scene_lags)
    }

    /// The stats range for lag `-1` of `own.scene_lags` (valid after `compose_scene_lags`).
    pub(super) fn scene_prev_pair_stats(&self) -> BufferRange<'_> {
        let lags = &self.own().scene_lags;
        let offset = lags.layout.stats_offset(0, -1) as u64;
        let bytes = PAIR_STATS_WORDS * WORD_BYTES;

        lags.stats.range(offset, bytes)
    }
}
