use anyhow::ensure;

use super::PassRingBuffers;
use super::clear::clear_slice;
use super::constants::{MAX_WINDOW_STEPS, POOLED_WORDS};
use super::cut::{self, CutOutputs, CutWindow, run_cut_flags};
use super::fine::{FineInputs, RecalcScratch, run_fine_cell_aligned};
use super::grid::PassGrid;
use super::guide::{FusedGuides, coarse_dims, run_downsample};
use super::params::{COARSE, COARSE_STEP, FINE, LEVELS, LevelSpec, PassParams};
use super::pool::apply_pooled;
use super::ring::{PAIR_STATS_WORDS, RingLayout, lag_slice, pass_reach, window_lags};
use super::search::{LevelInputs, LevelOutputs, LevelStarts, run_level_search};
use super::seed::extrapolate_seeds;
use super::stats::{
    Level3Inputs,
    QuickInputs,
    StatsScratch,
    run_level3_stats,
    run_quick_noise,
    run_quick_noise_if_unpooled,
};
use super::unrelated::{UnrelatedInputs, UnrelatedOutputs, run_unrelated_energy};
use crate::engine::align::StorageAlign;
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, WORD_BYTES};

/// The level whose guide the grain stats and the fine level read.
const FINEST: usize = LEVELS.len() - 1;

/// The frames one centre's pass reads, on rust-gpu.
///
/// Every frame must have been added with [MotionPass::add_frame]. A frame index must always
/// name the same picture, and an adjacent pair the same camera model.
pub(crate) struct WindowFrames<'a> {
    /// The index of the first frame of the window.
    pub first: u64,
    /// The consecutive frames the window holds from `first`.
    pub frames: u32,
    /// Camera models of the centre's lags in [window_lags] order, of
    /// [AFFINE_WORDS](crate::motion::AFFINE_WORDS) words each.
    pub lag_cameras: &'a GpuBuffer,
    /// Camera models of the adjacent pairs, the pair `first + s` to `first + s + 1` at index `s`.
    pub step_cameras: &'a GpuBuffer,
}

impl WindowFrames<'_> {
    /// One past the window's last frame.
    fn end(&self) -> u64 {
        self.first + u64::from(self.frames)
    }

    fn holds(&self, frame: u64) -> bool {
        self.first <= frame && frame < self.end()
    }
}

/// The window a ring slot's centre was last run over.
#[derive(Debug, Clone, Copy)]
struct CentreWindow {
    /// The centre frame.
    centre: u64,
    /// The window's first frame.
    first: u64,
    /// One past the window's last frame.
    end: u64,
}

/// One frame's guides.
#[derive(Clone)]
struct GuideSet {
    /// One guide per level of [LEVELS], from the coarsest.
    levels: Vec<GpuBuffer>,
    /// The coarse level's guide, the level-1 guide averaged down.
    coarse: GpuBuffer,
}

/// One frame's guides and the frame they were built from.
struct GuideSlot {
    /// The frame the guides were built from, `None` when the slot is empty.
    frame: Option<u64>,
    /// The frame's guides.
    guides: GuideSet,
}

/// The guides of the window's frames, kept by frame so each frame is blurred once.
struct GuideCache {
    /// The fused guide builder covering all three levels of [LEVELS].
    builder: FusedGuides,
    /// One row-blurred scratch plane per level between the fused row and column passes.
    scratch: [GpuBuffer; LEVELS.len()],
    /// One slot per frame of the widest window.
    slots: Vec<GuideSlot>,
}

impl GuideCache {
    fn new(client: &GpuClient, width: u32, height: u32, depth: u32) -> Result<Self, GpuError> {
        let plane_bytes = u64::from(width * height) * WORD_BYTES;
        let (coarse_width, coarse_height) = coarse_dims(width, height);
        let coarse_bytes = u64::from(coarse_width * coarse_height) * WORD_BYTES;

        let builder = FusedGuides::new(client, &LEVELS)?;

        let mut slots = Vec::with_capacity(depth as usize);
        for _ in 0..depth {
            let mut levels = Vec::with_capacity(LEVELS.len());
            for _ in &LEVELS {
                let guide = client.alloc(plane_bytes)?;
                levels.push(guide);
            }

            let coarse = client.alloc(coarse_bytes)?;
            let guides = GuideSet { levels, coarse };
            let slot = GuideSlot { frame: None, guides };
            slots.push(slot);
        }

        let scratch_0 = client.alloc(plane_bytes)?;
        let scratch_1 = client.alloc(plane_bytes)?;
        let scratch_2 = client.alloc(plane_bytes)?;
        let scratch = [scratch_0, scratch_1, scratch_2];

        Ok(Self {
            builder,
            scratch,
            slots,
        })
    }

    fn slot_index(&self, frame: u64) -> usize {
        (frame % self.slots.len() as u64) as usize
    }

    /// Queues the guides of `frame` from `plane`, unless its slot already holds them.
    fn build(
        &mut self,
        client: &GpuClient,
        frame: u64,
        plane: &GpuBuffer,
        width: u32,
        height: u32,
    ) -> Result<(), GpuError> {
        let index = self.slot_index(frame);
        let slot = &mut self.slots[index];
        if slot.frame == Some(frame) {
            return Ok(());
        }

        let scratch = [&self.scratch[0], &self.scratch[1], &self.scratch[2]];
        let guides = [
            &slot.guides.levels[0],
            &slot.guides.levels[1],
            &slot.guides.levels[2],
        ];
        self.builder.run(client, plane, width, height, scratch, guides)?;

        let level1 = &slot.guides.levels[0];
        run_downsample(client, level1, width, height, &slot.guides.coarse)?;

        slot.frame = Some(frame);

        Ok(())
    }

    fn holds(&self, frame: u64) -> bool {
        let index = self.slot_index(frame);

        self.slots[index].frame == Some(frame)
    }

    fn guides(&self, frame: u64) -> GuideSet {
        let index = self.slot_index(frame);
        let slot = &self.slots[index];
        assert_eq!(slot.frame, Some(frame), "frame {frame} has no guides");

        slot.guides.clone()
    }
}

/// Each adjacent pair's quick stats, level-1 costs, level-1 unrelated energies and least part
/// energies, kept by the pair's first frame.
struct StepCache {
    /// The first frame of the pair each slot holds, `None` when the slot is empty.
    frames: Vec<Option<u64>>,
    /// Each slot's pair stats.
    stats: GpuBuffer,
    /// Each slot's level-1 costs.
    costs: GpuBuffer,
    /// Each slot's level-1 unrelated energies, laid out as `costs`.
    unrelated: GpuBuffer,
    /// Each slot's least part energies, laid out as `costs`.
    parts: GpuBuffer,
    /// Bytes between two slots' stats.
    stats_stride_bytes: u64,
    /// Bytes between two slots' costs.
    cost_stride_bytes: u64,
    /// The level-1 blocks of each pair.
    level_blocks: u64,
}

impl StepCache {
    fn new(client: &GpuClient, level_blocks: u64, depth: u32, align: StorageAlign) -> Result<Self, GpuError> {
        let stats_stride_bytes = align.pad_bytes(PAIR_STATS_WORDS * WORD_BYTES);
        let cost_stride_bytes = align.pad_bytes(level_blocks * WORD_BYTES);
        let slots = u64::from(depth);

        Ok(Self {
            frames: vec![None; depth as usize],
            stats: client.alloc(stats_stride_bytes * slots)?,
            costs: client.alloc(cost_stride_bytes * slots)?,
            unrelated: client.alloc(cost_stride_bytes * slots)?,
            parts: client.alloc(cost_stride_bytes * slots)?,
            stats_stride_bytes,
            cost_stride_bytes,
            level_blocks,
        })
    }

    fn slot(&self, frame: u64) -> u32 {
        (frame % self.frames.len() as u64) as u32
    }

    fn holds(&self, frame: u64) -> bool {
        let slot = self.slot(frame);

        self.frames[slot as usize] == Some(frame)
    }

    fn stats_slice(&self, frame: u64) -> BufferRange<'_> {
        let slot = self.slot(frame);
        let offset = u64::from(slot) * self.stats_stride_bytes;
        let bytes = PAIR_STATS_WORDS * WORD_BYTES;

        self.stats.range(offset, bytes)
    }

    /// The slot of `frame` in a buffer laid out as `costs`.
    fn cost_slice<'a>(&self, buffer: &'a GpuBuffer, frame: u64) -> BufferRange<'a> {
        let slot = self.slot(frame);
        let offset = u64::from(slot) * self.cost_stride_bytes;
        let bytes = self.level_blocks * WORD_BYTES;

        buffer.range(offset, bytes)
    }

    fn mark(&mut self, frame: u64) {
        let slot = self.slot(frame);
        self.frames[slot as usize] = Some(frame);
    }

    fn word_stride(bytes: u64) -> u32 {
        (bytes / WORD_BYTES) as u32
    }
}

/// The ring of fine fields and pair stats, one slice per centre slot and lag.
struct PassRing {
    /// Each fine block's whole-pixel vector, two `i32` words per block.
    vectors: GpuBuffer,
    /// Each fine block's sub-pixel offset, laid out as the vectors.
    offsets: GpuBuffer,
    /// Each fine block's match cost.
    costs: GpuBuffer,
    /// The pair stats of each centre slot and lag.
    stats: GpuBuffer,
    /// Where each centre slot and lag sits in the buffers.
    layout: RingLayout,
}

impl PassRing {
    fn new(
        client: &GpuClient,
        grid: &PassGrid,
        reach: u32,
        depth: u32,
        align: StorageAlign,
    ) -> Result<Self, GpuError> {
        let layout = RingLayout::new(grid, reach, depth, align);
        let vector_bytes = layout.vector_bytes();
        let cost_bytes = layout.cost_bytes();
        let stats_bytes = layout.stats_bytes();
        let offset_words = (vector_bytes / WORD_BYTES) as usize;
        let zero_offsets = vec![0.0_f32; offset_words];

        Ok(Self {
            vectors: client.alloc(vector_bytes)?,
            offsets: client.upload(&zero_offsets)?,
            costs: client.alloc(cost_bytes)?,
            stats: client.alloc(stats_bytes)?,
            layout,
        })
    }

    fn buffers(&self) -> PassRingBuffers<'_> {
        PassRingBuffers {
            vectors: &self.vectors,
            offsets: &self.offsets,
            costs: &self.costs,
            stats: &self.stats,
            layout: &self.layout,
        }
    }

    fn slot(&self, frame: u64) -> u32 {
        let depth = u64::from(self.layout.depth());

        (frame % depth) as u32
    }

    /// The pair stats of `slot` and `lag`.
    fn stats_slice(&self, slot: u32, lag: i32) -> BufferRange<'_> {
        let offset = self.layout.stats_offset(slot, lag) as u64;
        let bytes = PAIR_STATS_WORDS * WORD_BYTES;

        self.stats.range(offset, bytes)
    }
}

/// One pair's search through the levels.
struct PairSearch<'a> {
    /// The guides of the pair's centre frame.
    centre: &'a GuideSet,
    /// The guides of the pair's neighbour frame.
    neighbour: &'a GuideSet,
    /// Level 1's extra starts, when the search takes them.
    seeds: Option<&'a GpuBuffer>,
    /// Camera models of [AFFINE_WORDS](crate::motion::AFFINE_WORDS) words each.
    camera: &'a GpuBuffer,
    /// The model of this pair within `camera`.
    camera_index: u32,
    /// The pair's stats words.
    stats: BufferRange<'a>,
    /// Where the first level writes its costs.
    first_costs: BufferRange<'a>,
    /// The coarse level, when it runs and level 1 also starts from it.
    coarse: Option<LevelSpec>,
}

/// The shared motion pass on rust-gpu, run once per centre frame for every lag.
///
/// It keeps the guides of the window's frames and each adjacent pair's cut inputs, so a frame or
/// pair is measured once while centres advance.
pub(crate) struct MotionPass {
    /// The frame width in pixels.
    width: u32,
    /// The frame height in pixels.
    height: u32,
    /// The knobs of every level.
    params: PassParams,
    /// The fine fields and stats of every centre slot and lag.
    ring: PassRing,
    /// The window each ring slot's centre was last run over.
    windows: Vec<Option<CentreWindow>>,
    /// The guides of the window's frames.
    guides: GuideCache,
    /// The cut inputs of the window's adjacent pairs.
    steps: StepCache,
    /// The per-block arrays of the grain stats.
    stats_scratch: StatsScratch,
    /// Worklist and indirect dispatch arguments for fine recalculation.
    recalc_scratch: RecalcScratch,
    /// Each level's vectors, two `i32` words per block.
    level_vectors: Vec<GpuBuffer>,
    /// Each level's costs, one word per block.
    level_costs: Vec<GpuBuffer>,
    /// The coarse level's vectors.
    coarse_vectors: GpuBuffer,
    /// The coarse level's costs.
    coarse_costs: GpuBuffer,
    /// Level 1's extra starts, extrapolated from the lags nearer the centre.
    seeds: GpuBuffer,
    /// The window's pooled quick stats, as the cut flags write them.
    pooled: GpuBuffer,
}

impl MotionPass {
    /// A pass for `width` by `height` frames whose ring holds `ring_depth` centres, its grain stats
    /// reduced on `cube_threads` threads.
    pub(crate) fn new(
        client: &GpuClient,
        width: u32,
        height: u32,
        temporal_radius: u32,
        ring_depth: u32,
        params: PassParams,
        cube_threads: u32,
    ) -> Result<Self, anyhow::Error> {
        let reach = pass_reach(temporal_radius);
        let steps = 2 * reach;
        ensure!(
            steps <= MAX_WINDOW_STEPS,
            "temporal radius {temporal_radius} is past the pass's {MAX_WINDOW_STEPS} pair window"
        );

        let alignment = client.properties().storage_offset_alignment;
        let align = StorageAlign::new(alignment);
        let fine_grid = PassGrid::for_level(width, height, &FINE);
        let ring = PassRing::new(client, &fine_grid, reach, ring_depth, align)?;
        let guides = GuideCache::new(client, width, height, steps + 1)?;
        let first_grid = PassGrid::for_level(width, height, &LEVELS[0]);
        let first_blocks = first_grid.blocks();
        let step_cache = StepCache::new(client, first_blocks, steps, align)?;
        let stats_scratch = StatsScratch::new(client, width, height, cube_threads)?;
        let recalc_scratch = RecalcScratch::new(client, width, height)?;

        let mut level_vectors = Vec::with_capacity(LEVELS.len());
        let mut level_costs = Vec::with_capacity(LEVELS.len());
        for level in &LEVELS {
            let grid = PassGrid::for_level(width, height, level);
            let blocks = grid.blocks();
            let vectors = client.alloc(blocks * 2 * WORD_BYTES)?;
            let costs = client.alloc(blocks * WORD_BYTES)?;
            level_vectors.push(vectors);
            level_costs.push(costs);
        }

        let (coarse_width, coarse_height) = coarse_dims(width, height);
        let coarse_grid = PassGrid::for_level(coarse_width, coarse_height, &COARSE);
        let coarse_blocks = coarse_grid.blocks();
        let pooled_bytes = u64::from(POOLED_WORDS) * WORD_BYTES;

        Ok(Self {
            width,
            height,
            params,
            ring,
            windows: vec![None; ring_depth as usize],
            guides,
            steps: step_cache,
            stats_scratch,
            recalc_scratch,
            level_vectors,
            level_costs,
            coarse_vectors: client.alloc(coarse_blocks * 2 * WORD_BYTES)?,
            coarse_costs: client.alloc(coarse_blocks * WORD_BYTES)?,
            seeds: client.alloc(first_blocks * 2 * WORD_BYTES)?,
            pooled: client.alloc(pooled_bytes)?,
        })
    }

    /// The ring's buffers and layout.
    pub(crate) fn ring(&self) -> PassRingBuffers<'_> {
        self.ring.buffers()
    }

    /// The ring slot of centre `frame`.
    pub(crate) fn ring_slot(&self, frame: u64) -> u32 {
        self.ring.slot(frame)
    }

    /// Whether the ring holds the lag from `centre` to `neighbour`.
    ///
    /// It does when the centre's last pass ran over a window holding `neighbour`.
    pub(crate) fn holds_lag(&self, centre: u64, neighbour: u64) -> bool {
        let slot = self.ring.slot(centre);
        let Some(window) = self.windows[slot as usize] else {
            return false;
        };

        let inside = window.first <= neighbour && neighbour < window.end;

        window.centre == centre && inside && neighbour != centre
    }

    /// Queues the guides of the `width` by `height` luma `plane` of `frame`, unless the pass
    /// already holds them.
    pub(crate) fn add_frame(
        &mut self,
        client: &GpuClient,
        frame: u64,
        plane: &GpuBuffer,
    ) -> Result<(), GpuError> {
        self.guides.build(client, frame, plane, self.width, self.height)
    }

    /// Forgets every frame and pair the pass holds, so frame indices may name new pictures.
    pub(crate) fn reset(&mut self) {
        for slot in &mut self.guides.slots {
            slot.frame = None;
        }

        self.steps.frames.fill(None);
        self.windows.fill(None);
    }

    /// Queues the pass for `centre_frame` into its ring slot.
    ///
    /// The cut flags and the pooled quick stats come first, then every lag in order of increasing
    /// distance, then zeros over the slices no lag of the window takes. The window must hold the
    /// centre and at most `2 * reach + 1` frames.
    pub(crate) fn run_centre(
        &mut self,
        client: &GpuClient,
        centre_frame: u64,
        window: &WindowFrames,
    ) -> Result<(), anyhow::Error> {
        let span = self.ring.layout.span();
        ensure!(
            window.holds(centre_frame),
            "centre {centre_frame} lies outside its window"
        );
        ensure!(
            window.frames <= span + 1,
            "the window around {centre_frame} holds more than {} frames",
            span + 1
        );

        for frame in window.first..window.end() {
            ensure!(
                self.guides.holds(frame),
                "frame {frame} of the window was never added"
            );
        }

        let steps = u64::from(window.frames).saturating_sub(1);
        for step in 0..steps {
            self.run_step(client, window, step)?;
        }

        self.run_cut_flags(client, window, centre_frame)?;

        let centre_index = (centre_frame - window.first) as u32;
        let lags = window_lags(centre_index, window.frames);
        let mut order: Vec<(u32, i32)> = (0u32..).zip(lags.iter().copied()).collect();
        order.sort_by_key(|(_, lag)| (lag.unsigned_abs(), *lag));
        for (camera_index, lag) in order {
            self.run_lag(client, window, centre_frame, lag, camera_index)?;
        }

        let slot = self.ring.slot(centre_frame);
        let fine_grid = PassGrid::for_level(self.width, self.height, &FINE);
        let used_slices: Vec<u32> = lags.iter().map(|lag| lag_slice(*lag, span)).collect();
        for slice in 0..span {
            if !used_slices.contains(&slice) {
                let ring = self.ring.buffers();
                clear_slice(client, &ring, slot, slice, &fine_grid)?;
            }
        }

        self.windows[slot as usize] = Some(CentreWindow {
            centre: centre_frame,
            first: window.first,
            end: window.end(),
        });

        Ok(())
    }

    /// Queues the quick stats, level-1 costs and level-1 unrelated energies of the pair from frame
    /// `first + step` to the next, unless the cache holds them.
    fn run_step(
        &mut self,
        client: &GpuClient,
        window: &WindowFrames,
        step: u64,
    ) -> Result<(), anyhow::Error> {
        let frame = window.first + step;
        if self.steps.holds(frame) {
            return Ok(());
        }

        let centre = self.guides.guides(frame);
        let neighbour = self.guides.guides(frame + 1);
        let stats = self.steps.stats_slice(frame);
        let costs = self.steps.cost_slice(&self.steps.costs, frame);
        let search = PairSearch {
            centre: &centre,
            neighbour: &neighbour,
            seeds: None,
            camera: window.step_cameras,
            camera_index: step as u32,
            stats,
            first_costs: costs,
            coarse: Some(COARSE_STEP),
        };
        self.run_quick(client, &search)?;
        self.search_levels(client, &search, 1)?;

        let unrelated_inputs = UnrelatedInputs {
            vectors: &self.level_vectors[0],
            centre: &centre.levels[0],
            neighbour: &neighbour.levels[0],
            width: self.width,
            height: self.height,
        };
        let energies = self.steps.cost_slice(&self.steps.unrelated, frame);
        let part_energies = self.steps.cost_slice(&self.steps.parts, frame);
        let unrelated_outputs = UnrelatedOutputs {
            energies,
            part_energies,
        };
        run_unrelated_energy(client, &unrelated_inputs, &LEVELS[0], &unrelated_outputs)?;

        self.steps.mark(frame);

        Ok(())
    }

    fn run_lag(
        &self,
        client: &GpuClient,
        window: &WindowFrames,
        centre_frame: u64,
        lag: i32,
        camera_index: u32,
    ) -> Result<(), anyhow::Error> {
        let slot = self.ring.slot(centre_frame);
        let lag_offset = i64::from(lag);
        let neighbour_frame = centre_frame.saturating_add_signed(lag_offset);
        let centre = self.guides.guides(centre_frame);
        let neighbour = self.guides.guides(neighbour_frame);
        let stats = self.ring.stats_slice(slot, lag);

        let seeded = lag.unsigned_abs() >= 2;
        if seeded {
            let ring = self.ring.buffers();
            extrapolate_seeds(client, &ring, slot, lag, self.width, self.height, &self.seeds)?;
        }

        let search = PairSearch {
            centre: &centre,
            neighbour: &neighbour,
            seeds: seeded.then_some(&self.seeds),
            camera: window.lag_cameras,
            camera_index,
            stats,
            first_costs: self.level_costs[0].whole(),
            coarse: Some(COARSE),
        };
        self.run_quick_if_unpooled(client, &search)?;
        apply_pooled(client, &self.pooled, stats)?;
        self.search_levels(client, &search, LEVELS.len())?;

        let level3 = Level3Inputs {
            vectors: &self.level_vectors[FINEST],
            centre: &centre.levels[FINEST],
            neighbour: &neighbour.levels[FINEST],
            width: self.width,
            height: self.height,
        };
        run_level3_stats(client, &level3, &self.stats_scratch, stats)?;

        let fine = FineInputs {
            parent: &self.level_vectors[FINEST],
            centre: &centre.levels[FINEST],
            neighbour: &neighbour.levels[FINEST],
            width: self.width,
            height: self.height,
            params: self.params,
        };
        let ring = self.ring.buffers();
        run_fine_cell_aligned(client, &fine, &self.recalc_scratch, &ring, slot, lag)?;

        Ok(())
    }

    fn run_quick(&self, client: &GpuClient, search: &PairSearch) -> Result<(), GpuError> {
        let quick = self.quick_inputs(search);

        run_quick_noise(client, &quick, &self.stats_scratch, search.stats)
    }

    fn run_quick_if_unpooled(&self, client: &GpuClient, search: &PairSearch) -> Result<(), GpuError> {
        let quick = self.quick_inputs(search);

        run_quick_noise_if_unpooled(client, &quick, &self.stats_scratch, &self.pooled, search.stats)
    }

    fn quick_inputs<'a>(&self, search: &'a PairSearch<'a>) -> QuickInputs<'a> {
        QuickInputs {
            centre: &search.centre.levels[FINEST],
            neighbour: &search.neighbour.levels[FINEST],
            camera: search.camera,
            camera_index: search.camera_index,
            width: self.width,
            height: self.height,
            quantile: self.params.guide_quantile,
        }
    }

    /// Queues the search of the first `depth` levels of one pair, each seeded by the one before,
    /// after the coarse level when the search takes it.
    fn search_levels(&self, client: &GpuClient, search: &PairSearch, depth: usize) -> Result<(), GpuError> {
        if let Some(coarse_level) = &search.coarse {
            self.search_coarse(client, search, coarse_level)?;
        }

        for (index, level) in LEVELS.iter().take(depth).enumerate() {
            let first = index == 0;
            let coarse = search.coarse.map(|_| &self.coarse_vectors);
            let starts = if first {
                LevelStarts::Camera {
                    seeds: search.seeds,
                    coarse,
                }
            } else {
                LevelStarts::Parent(&self.level_vectors[index - 1])
            };
            let costs = if first {
                search.first_costs
            } else {
                self.level_costs[index].whole()
            };

            let inputs = LevelInputs {
                centre: &search.centre.levels[index],
                neighbour: &search.neighbour.levels[index],
                starts,
                camera: search.camera,
                camera_index: search.camera_index,
                guide_stats: search.stats,
                width: self.width,
                height: self.height,
                params: self.params,
            };
            let outputs = LevelOutputs {
                vectors: self.level_vectors[index].whole(),
                costs,
            };
            run_level_search(client, level, &inputs, &outputs)?;
        }

        Ok(())
    }

    /// Queues the search of `coarse_level` of one pair into the coarse vectors.
    fn search_coarse(
        &self,
        client: &GpuClient,
        search: &PairSearch,
        coarse_level: &LevelSpec,
    ) -> Result<(), GpuError> {
        let (coarse_width, coarse_height) = coarse_dims(self.width, self.height);
        let inputs = LevelInputs {
            centre: &search.centre.coarse,
            neighbour: &search.neighbour.coarse,
            starts: LevelStarts::Coarse,
            camera: search.camera,
            camera_index: search.camera_index,
            guide_stats: search.stats,
            width: coarse_width,
            height: coarse_height,
            params: self.params,
        };
        let outputs = LevelOutputs {
            vectors: self.coarse_vectors.whole(),
            costs: self.coarse_costs.whole(),
        };

        run_level_search(client, coarse_level, &inputs, &outputs)
    }

    /// Queues the `cut` word of every ring slice of the centre and the window's pooled quick
    /// stats.
    fn run_cut_flags(
        &self,
        client: &GpuClient,
        window: &WindowFrames,
        centre_frame: u64,
    ) -> Result<(), GpuError> {
        let slot = self.ring.slot(centre_frame);
        let layout = &self.ring.layout;
        let span = layout.span();
        let level_grid = PassGrid::for_level(self.width, self.height, &LEVELS[0]);

        let cache = cut::StepCache {
            stats: &self.steps.stats,
            costs: &self.steps.costs,
            unrelated: &self.steps.unrelated,
            parts: &self.steps.parts,
            slots: self.steps.frames.len() as u32,
            stats_stride: StepCache::word_stride(self.steps.stats_stride_bytes),
            cost_stride: StepCache::word_stride(self.steps.cost_stride_bytes),
            level_blocks: level_grid.blocks() as u32,
        };
        let cut_window = CutWindow {
            first_slot: self.steps.slot(window.first),
            frames: window.frames,
            centre_index: (centre_frame - window.first) as u32,
        };

        // Lag 1 takes the centre's first slice.
        let stats_offset = layout.stats_offset(slot, 1) as u64;
        let stats_bytes = u64::from(span) * layout.stats_stride_bytes;
        let outputs = CutOutputs {
            ring_stats: self.ring.stats.range(stats_offset, stats_bytes),
            stats_stride: StepCache::word_stride(layout.stats_stride_bytes),
            span,
            pooled: &self.pooled,
        };

        run_cut_flags(client, &cache, &cut_window, &outputs, &self.params)
    }
}
