#![expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]

use anyhow::ensure;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::fine::{FineInputs, run_fine};
use super::grid::PassGrid;
use super::guide::{LevelGuide, coarse_dims, run_downsample};
use super::kernels::{
    CLEAR_UNITS,
    CUT_UNITS,
    MAX_WINDOW_STEPS,
    POOLED_WORDS,
    SEED_UNITS,
    pass_clear_lag,
    pass_cut_flags,
    pass_extrapolate_seeds,
    pass_pool_quick,
};
use super::params::{COARSE, COARSE_STEP, FINE, LEVELS, LevelSpec, PassParams};
use super::ring::{PAIR_STATS_WORDS, PassRing, lag_slice, pass_reach, window_lags};
use super::search::{LevelInputs, LevelOutputs, LevelStarts, run_level_search};
use super::stats::{Level3Inputs, QuickInputs, StatsScratch, run_level3_stats, run_quick_noise};
use super::unrelated::{UnrelatedInputs, UnrelatedOutputs, run_unrelated_energy};
use crate::engine::align::StorageAlign;

/// The level whose guide the grain stats and the fine level read.
const FINEST: usize = LEVELS.len() - 1;

/// The frames one centre's pass reads.
///
/// Every frame must have been added with [MotionPass::add_frame]. A frame index must always name
/// the same picture, and an adjacent pair the same camera model, because the pass keeps per-frame
/// and per-pair work between centres.
pub(crate) struct WindowFrames<'a> {
    /// The index of the first frame of the window.
    pub first: u64,
    /// The consecutive frames the window holds from `first`.
    pub frames: u32,
    /// Camera models of the centre's lags in [window_lags] order, of
    /// [AFFINE_WORDS](crate::motion::AFFINE_WORDS) words each.
    pub lag_cameras: &'a Handle,
    /// Camera models of the adjacent pairs, the pair `first + s` to `first + s + 1` at index `s`.
    pub step_cameras: &'a Handle,
}

impl WindowFrames<'_> {
    /// One past the window's last frame.
    fn end(&self) -> u64 {
        self.first + u64::from(self.frames)
    }

    fn holds(&self, frame: u64) -> bool {
        self.first <= frame && frame < self.end()
    }

    /// The lags from `centre_frame` to every other frame of the window, oldest first.
    fn lags(&self, centre_frame: u64) -> Vec<i32> {
        let centre_index = (centre_frame - self.first) as u32;

        window_lags(centre_index, self.frames)
    }
}

/// The window a ring slot's centre was last run over.
#[derive(Debug, Clone, Copy)]
struct CentreWindow {
    centre: u64,
    first: u64,
    end: u64,
}

/// One frame's guides.
#[derive(Clone)]
struct GuideSet {
    /// One guide per level of [LEVELS], from the coarsest.
    levels: Vec<Handle>,
    /// The coarse level's guide, the level-1 guide averaged down.
    coarse: Handle,
}

/// One frame's guides and the frame they were built from.
struct GuideSlot {
    frame: Option<u64>,
    guides: GuideSet,
}

/// The guides of the window's frames, kept by frame so each frame is blurred once.
struct GuideCache {
    builders: Vec<LevelGuide>,
    scratch: Handle,
    slots: Vec<GuideSlot>,
}

impl GuideCache {
    fn new(client: &Client, width: u32, height: u32, depth: u32) -> Self {
        let plane_bytes = (width * height) as usize * size_of::<f32>();
        let (coarse_width, coarse_height) = coarse_dims(width, height);
        let coarse_bytes = (coarse_width * coarse_height) as usize * size_of::<f32>();
        let builders = LEVELS
            .iter()
            .map(|level| LevelGuide::new(client, level))
            .collect();
        let mut slots = Vec::with_capacity(depth as usize);
        for _ in 0..depth {
            let levels = LEVELS.iter().map(|_| client.empty(plane_bytes)).collect();
            let coarse = client.empty(coarse_bytes);
            let guides = GuideSet { levels, coarse };
            let slot = GuideSlot { frame: None, guides };
            slots.push(slot);
        }

        let scratch = client.empty(plane_bytes);

        Self {
            builders,
            scratch,
            slots,
        }
    }

    fn slot_index(&self, frame: u64) -> usize {
        (frame % self.slots.len() as u64) as usize
    }

    /// Builds the guides of `frame` from `plane`, unless its slot already holds them.
    fn build(&mut self, client: &Client, frame: u64, plane: &Handle, width: u32, height: u32) {
        let index = self.slot_index(frame);
        let slot = &mut self.slots[index];
        if slot.frame == Some(frame) {
            return;
        }

        for (builder, guide) in self.builders.iter().zip(&slot.guides.levels) {
            builder.run(client, plane, width, height, &self.scratch, guide);
        }

        run_downsample(client, &slot.guides.levels[0], width, height, &slot.guides.coarse);

        slot.frame = Some(frame);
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
    frames: Vec<Option<u64>>,
    stats: Handle,
    costs: Handle,
    /// Laid out as `costs` is.
    unrelated: Handle,
    /// Laid out as `costs` is.
    parts: Handle,
    stats_stride_bytes: u64,
    cost_stride_bytes: u64,
}

impl StepCache {
    fn new(client: &Client, level_blocks: u64, depth: u32) -> Self {
        let align = StorageAlign::from_client(client);
        let word = size_of::<f32>() as u64;
        let stats_stride_bytes = align.pad_bytes(PAIR_STATS_WORDS * word);
        let cost_stride_bytes = align.pad_bytes(level_blocks * word);
        let stats = client.empty((stats_stride_bytes * u64::from(depth)) as usize);
        let costs = client.empty((cost_stride_bytes * u64::from(depth)) as usize);
        let unrelated = client.empty((cost_stride_bytes * u64::from(depth)) as usize);
        let parts = client.empty((cost_stride_bytes * u64::from(depth)) as usize);

        Self {
            frames: vec![None; depth as usize],
            stats,
            costs,
            unrelated,
            parts,
            stats_stride_bytes,
            cost_stride_bytes,
        }
    }

    fn slot(&self, frame: u64) -> u32 {
        (frame % self.frames.len() as u64) as u32
    }

    fn holds(&self, frame: u64) -> bool {
        let slot = self.slot(frame);
        self.frames[slot as usize] == Some(frame)
    }

    fn stats_slice(&self, frame: u64) -> Handle {
        let slot = self.slot(frame);
        let offset = u64::from(slot) * self.stats_stride_bytes;

        self.stats.clone().offset_start(offset)
    }

    fn cost_slice(&self, frame: u64) -> Handle {
        let slot = self.slot(frame);
        let offset = u64::from(slot) * self.cost_stride_bytes;

        self.costs.clone().offset_start(offset)
    }

    fn unrelated_slice(&self, frame: u64) -> Handle {
        let slot = self.slot(frame);
        let offset = u64::from(slot) * self.cost_stride_bytes;

        self.unrelated.clone().offset_start(offset)
    }

    fn part_slice(&self, frame: u64) -> Handle {
        let slot = self.slot(frame);
        let offset = u64::from(slot) * self.cost_stride_bytes;

        self.parts.clone().offset_start(offset)
    }

    fn mark(&mut self, frame: u64) {
        let slot = self.slot(frame);
        self.frames[slot as usize] = Some(frame);
    }

    fn word_stride(bytes: u64) -> u32 {
        (bytes / size_of::<f32>() as u64) as u32
    }
}

/// One pair's search through the levels.
struct PairSearch<'a> {
    centre: &'a GuideSet,
    neighbour: &'a GuideSet,
    seeds: Option<&'a Handle>,
    camera: &'a Handle,
    camera_index: u32,
    stats: &'a Handle,
    /// Where the first level writes its costs.
    first_costs: &'a Handle,
    /// The coarse level, when it runs and level 1 also starts from it.
    coarse: Option<LevelSpec>,
}

/// The shared motion pass, run once per centre frame for every lag.
///
/// It keeps the guides of the window's frames and each adjacent pair's cut inputs, so a frame or
/// pair is measured once while centres advance. Every result depends only on the frames of the
/// centre's window and their camera models.
pub(crate) struct MotionPass {
    width: u32,
    height: u32,
    params: PassParams,
    ring: PassRing,
    /// The window each ring slot's centre was last run over.
    windows: Vec<Option<CentreWindow>>,
    guides: GuideCache,
    steps: StepCache,
    stats_scratch: StatsScratch,
    level_vectors: Vec<Handle>,
    level_costs: Vec<Handle>,
    coarse_vectors: Handle,
    coarse_costs: Handle,
    seeds: Handle,
    /// One word bound in place of a parent or seeds a level search does not read.
    unused: Handle,
    /// The window's pooled quick stats, as [pass_cut_flags] writes them.
    pooled: Handle,
}

impl MotionPass {
    /// A pass for `width` by `height` frames whose ring holds `ring_depth` centres.
    pub(crate) fn new(
        client: &Client,
        width: u32,
        height: u32,
        temporal_radius: u32,
        ring_depth: u32,
        params: PassParams,
    ) -> Result<Self, anyhow::Error> {
        let reach = pass_reach(temporal_radius);
        let steps = 2 * reach;
        ensure!(
            steps <= MAX_WINDOW_STEPS,
            "temporal radius {temporal_radius} is past the pass's {MAX_WINDOW_STEPS} pair window"
        );

        let fine_grid = PassGrid::for_level(width, height, &FINE);
        let ring = PassRing::new(client, fine_grid, reach, ring_depth);
        let guides = GuideCache::new(client, width, height, steps + 1);
        let first_grid = PassGrid::for_level(width, height, &LEVELS[0]);
        let step_cache = StepCache::new(client, first_grid.blocks(), steps);
        let stats_scratch = StatsScratch::new(client, width, height);

        let mut level_vectors = Vec::with_capacity(LEVELS.len());
        let mut level_costs = Vec::with_capacity(LEVELS.len());
        for level in &LEVELS {
            let grid = PassGrid::for_level(width, height, level);
            let blocks = grid.blocks() as usize;
            let vectors = client.empty(blocks * 2 * size_of::<i32>());
            let costs = client.empty(blocks * size_of::<f32>());
            level_vectors.push(vectors);
            level_costs.push(costs);
        }

        let (coarse_width, coarse_height) = coarse_dims(width, height);
        let coarse_grid = PassGrid::for_level(coarse_width, coarse_height, &COARSE);
        let coarse_blocks = coarse_grid.blocks() as usize;
        let coarse_vectors = client.empty(coarse_blocks * 2 * size_of::<i32>());
        let coarse_costs = client.empty(coarse_blocks * size_of::<f32>());

        let seed_bytes = first_grid.blocks() as usize * 2 * size_of::<i32>();
        let seeds = client.empty(seed_bytes);
        let pooled = client.empty(POOLED_WORDS as usize * size_of::<f32>());
        let unused = client.empty(size_of::<i32>());

        Ok(Self {
            width,
            height,
            params,
            ring,
            windows: vec![None; ring_depth as usize],
            guides,
            steps: step_cache,
            stats_scratch,
            level_vectors,
            level_costs,
            coarse_vectors,
            coarse_costs,
            seeds,
            unused,
            pooled,
        })
    }

    pub(crate) fn ring(&self) -> &PassRing {
        &self.ring
    }

    pub(crate) fn params(&self) -> &PassParams {
        &self.params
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

    /// Blurs the `width` by `height` luma `plane` of `frame` into its guides, unless the pass
    /// already holds them.
    ///
    /// The pass holds the guides of the `2 * reach + 1` frames added last.
    pub(crate) fn add_frame(&mut self, client: &Client, frame: u64, plane: &Handle) {
        self.guides.build(client, frame, plane, self.width, self.height);
    }

    /// Forgets every frame and pair the pass holds, so frame indices may name new pictures.
    pub(crate) fn reset(&mut self) {
        for slot in &mut self.guides.slots {
            slot.frame = None;
        }

        self.steps.frames.fill(None);
        self.windows.fill(None);
    }

    /// Runs the pass for `centre_frame` into its ring slot.
    ///
    /// The pass first flags the lags that cross a scene cut and pools the quick grain estimate
    /// over the window's adjacent pairs. Lags then run in order of increasing distance. Each lag
    /// takes the pooled quick estimate, or its own when no pair pooled, the coarse level, levels 1
    /// to 3, the level-3 grain stats, the recalculation and the sub-pixel offsets. Level 1 also
    /// searches around the coarse level's motion, and from lag 2 out around the motion
    /// extrapolated from the two lags nearer the centre.
    ///
    /// The window must hold the centre and at most `2 * reach + 1` frames, and may sit off centre.
    /// The pass runs every lag of the window. A lag the window lacks reads as cut, with zero
    /// vectors, offsets, costs and grain stats.
    pub(crate) fn run_centre(
        &mut self,
        client: &Client,
        centre_frame: u64,
        window: &WindowFrames,
    ) -> Result<(), anyhow::Error> {
        let span = self.ring.layout().span();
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

        self.run_cut_flags(client, window, centre_frame);

        let lags = window.lags(centre_frame);
        let mut order: Vec<(u32, i32)> = (0u32..).zip(lags.iter().copied()).collect();
        order.sort_by_key(|(_, lag)| (lag.unsigned_abs(), *lag));
        for (camera_index, lag) in order {
            self.run_lag(client, window, centre_frame, lag, camera_index)?;
        }

        let used_slices: Vec<u32> = lags.iter().map(|lag| lag_slice(*lag, span)).collect();
        for slice in 0..span {
            if !used_slices.contains(&slice) {
                self.clear_slice(client, centre_frame, slice);
            }
        }

        let slot = self.ring.slot(centre_frame);
        self.windows[slot as usize] = Some(CentreWindow {
            centre: centre_frame,
            first: window.first,
            end: window.end(),
        });

        Ok(())
    }

    /// Measures the quick stats, level-1 costs and level-1 unrelated energies of the pair from
    /// frame `first + step` to the next, unless the cache holds them.
    ///
    /// The coarse level reaches less far than a lag's, since a wider search finds matches across a
    /// scene cut.
    fn run_step(&mut self, client: &Client, window: &WindowFrames, step: u64) -> Result<(), anyhow::Error> {
        let frame = window.first + step;
        if self.steps.holds(frame) {
            return Ok(());
        }

        let centre = self.guides.guides(frame);
        let neighbour = self.guides.guides(frame + 1);
        let stats = self.steps.stats_slice(frame);
        let costs = self.steps.cost_slice(frame);
        let search = PairSearch {
            centre: &centre,
            neighbour: &neighbour,
            seeds: None,
            camera: window.step_cameras,
            camera_index: step as u32,
            stats: &stats,
            first_costs: &costs,
            coarse: Some(COARSE_STEP),
        };
        self.run_quick(client, &search)?;
        self.search_levels(client, &search, 1)?;

        let unrelated = self.steps.unrelated_slice(frame);
        let parts = self.steps.part_slice(frame);
        let unrelated_outputs = UnrelatedOutputs {
            energies: &unrelated,
            part_energies: &parts,
        };
        let unrelated_inputs = UnrelatedInputs {
            vectors: &self.level_vectors[0],
            centre: &centre.levels[0],
            neighbour: &neighbour.levels[0],
            width: self.width,
            height: self.height,
        };
        run_unrelated_energy(client, &unrelated_inputs, &LEVELS[0], &unrelated_outputs);

        self.steps.mark(frame);

        Ok(())
    }

    fn run_lag(
        &self,
        client: &Client,
        window: &WindowFrames,
        centre_frame: u64,
        lag: i32,
        camera_index: u32,
    ) -> Result<(), anyhow::Error> {
        let slot = self.ring.slot(centre_frame);
        let neighbour_frame = centre_frame.saturating_add_signed(i64::from(lag));
        let centre = self.guides.guides(centre_frame);
        let neighbour = self.guides.guides(neighbour_frame);
        let stats_offset = self.ring.stats_offset(slot, lag) as u64;
        let stats = self.ring.stats.clone().offset_start(stats_offset);

        let seeded = lag.unsigned_abs() >= 2;
        if seeded {
            self.extrapolate_seeds(client, slot, lag);
        }

        let search = PairSearch {
            centre: &centre,
            neighbour: &neighbour,
            seeds: seeded.then_some(&self.seeds),
            camera: window.lag_cameras,
            camera_index,
            stats: &stats,
            first_costs: &self.level_costs[0],
            coarse: Some(COARSE),
        };
        self.run_quick(client, &search)?;
        self.apply_pooled(client, &stats);
        self.search_levels(client, &search, LEVELS.len())?;

        let level3 = Level3Inputs {
            vectors: &self.level_vectors[FINEST],
            centre: &centre.levels[FINEST],
            neighbour: &neighbour.levels[FINEST],
            width: self.width,
            height: self.height,
        };
        run_level3_stats(client, &level3, &self.stats_scratch, &stats)?;

        let fine = FineInputs {
            parent: &self.level_vectors[FINEST],
            centre: &centre.levels[FINEST],
            neighbour: &neighbour.levels[FINEST],
            width: self.width,
            height: self.height,
            params: self.params,
        };

        run_fine(client, &fine, &self.ring, slot, lag)
    }

    /// Zeroes everything but the cut word of a ring slice no lag of the window takes.
    fn clear_slice(&self, client: &Client, centre_frame: u64, slice: u32) {
        // Lag `slice + 1` is one of the lags this slice holds.
        let lag = slice as i32 + 1;
        let slot = self.ring.slot(centre_frame);
        let grid = PassGrid::for_level(self.width, self.height, &FINE);
        let blocks = grid.blocks() as u32;
        let vector_offset = self.ring.vector_offset(slot, lag) as u64;
        let offset_offset = self.ring.offset_offset(slot, lag) as u64;
        let cost_offset = self.ring.cost_offset(slot, lag) as u64;
        let stats_offset = self.ring.stats_offset(slot, lag) as u64;
        let vectors = self.ring.vectors.clone().offset_start(vector_offset);
        let offsets = self.ring.offsets.clone().offset_start(offset_offset);
        let costs = self.ring.costs.clone().offset_start(cost_offset);
        let stats = self.ring.stats.clone().offset_start(stats_offset);
        let cube_count = CubeCount::new_1d(blocks.div_ceil(CLEAR_UNITS));
        let dim = CubeDim::new_1d(CLEAR_UNITS);

        unsafe {
            let vectors_arg = BufferArg::from_raw_parts(vectors, (blocks * 2) as usize);
            let offsets_arg = BufferArg::from_raw_parts(offsets, (blocks * 2) as usize);
            let costs_arg = BufferArg::from_raw_parts(costs, blocks as usize);
            let stats_arg = BufferArg::from_raw_parts(stats, PAIR_STATS_WORDS as usize);

            pass_clear_lag::launch_unchecked(
                client,
                cube_count,
                dim,
                vectors_arg,
                offsets_arg,
                costs_arg,
                stats_arg,
                blocks,
            );
        }
    }

    fn run_quick(&self, client: &Client, search: &PairSearch) -> Result<(), anyhow::Error> {
        let quick = QuickInputs {
            centre: &search.centre.levels[FINEST],
            neighbour: &search.neighbour.levels[FINEST],
            camera: search.camera,
            camera_index: search.camera_index,
            width: self.width,
            height: self.height,
            quantile: self.params.guide_quantile,
        };

        run_quick_noise(client, &quick, &self.stats_scratch, search.stats)
    }

    /// Writes the window's pooled quick stats over one lag's own, when any pair pooled.
    fn apply_pooled(&self, client: &Client, stats: &Handle) {
        unsafe {
            let pooled_arg = BufferArg::from_raw_parts(self.pooled.clone(), POOLED_WORDS as usize);
            let stats_arg = BufferArg::from_raw_parts(stats.clone(), PAIR_STATS_WORDS as usize);

            pass_pool_quick::launch_unchecked(
                client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(1),
                pooled_arg,
                stats_arg,
            );
        }
    }

    /// Searches the first `depth` levels of one pair, each seeded by the one before, after the
    /// coarse level when the search takes it.
    fn search_levels(&self, client: &Client, search: &PairSearch, depth: usize) -> Result<(), anyhow::Error> {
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
                &self.level_costs[index]
            };

            let inputs = LevelInputs {
                centre: &search.centre.levels[index],
                neighbour: &search.neighbour.levels[index],
                starts,
                unused: &self.unused,
                camera: search.camera,
                camera_index: search.camera_index,
                guide_stats: search.stats,
                width: self.width,
                height: self.height,
                params: self.params,
            };
            let outputs = LevelOutputs {
                vectors: &self.level_vectors[index],
                costs,
            };
            run_level_search(client, level, &inputs, &outputs)?;
        }

        Ok(())
    }

    /// Searches `coarse_level` of one pair into the coarse vectors.
    fn search_coarse(
        &self,
        client: &Client,
        search: &PairSearch,
        coarse_level: &LevelSpec,
    ) -> Result<(), anyhow::Error> {
        let (coarse_width, coarse_height) = coarse_dims(self.width, self.height);
        let coarse_inputs = LevelInputs {
            centre: &search.centre.coarse,
            neighbour: &search.neighbour.coarse,
            starts: LevelStarts::Coarse,
            unused: &self.unused,
            camera: search.camera,
            camera_index: search.camera_index,
            guide_stats: search.stats,
            width: coarse_width,
            height: coarse_height,
            params: self.params,
        };
        let coarse_outputs = LevelOutputs {
            vectors: &self.coarse_vectors,
            costs: &self.coarse_costs,
        };
        run_level_search(client, coarse_level, &coarse_inputs, &coarse_outputs)
    }

    /// Writes level 1's extra starts for `lag`, from the fine fields of the two lags nearer the
    /// centre.
    fn extrapolate_seeds(&self, client: &Client, slot: u32, lag: i32) {
        let toward = lag.signum();
        let has_before = lag.unsigned_abs() > 2;
        let previous_offset = self.ring.vector_offset(slot, lag - toward) as u64;
        let previous = self.ring.vectors.clone().offset_start(previous_offset);
        let before = if has_before {
            let before_offset = self.ring.vector_offset(slot, lag - 2 * toward) as u64;
            self.ring.vectors.clone().offset_start(before_offset)
        } else {
            previous.clone()
        };

        let level = &LEVELS[0];
        let grid = PassGrid::for_level(self.width, self.height, level);
        let fine_grid = PassGrid::for_level(self.width, self.height, &FINE);
        let blocks = grid.blocks() as u32;
        let fine_len = (fine_grid.blocks() * 2) as usize;
        let cube_count = CubeCount::new_1d(blocks.div_ceil(SEED_UNITS));
        let dim = CubeDim::new_1d(SEED_UNITS);

        unsafe {
            let previous_arg = BufferArg::from_raw_parts(previous, fine_len);
            let before_arg = BufferArg::from_raw_parts(before, fine_len);
            let seeds_arg = BufferArg::from_raw_parts(self.seeds.clone(), (blocks * 2) as usize);

            pass_extrapolate_seeds::launch_unchecked(
                client,
                cube_count,
                dim,
                previous_arg,
                before_arg,
                seeds_arg,
                grid.blocks_x,
                grid.blocks_y,
                fine_grid.blocks_x,
                fine_grid.blocks_y,
                level.step,
                FINE.step,
                has_before,
            );
        }
    }

    /// Writes the `cut` word of every ring slice of the centre and the window's pooled quick stats.
    fn run_cut_flags(&self, client: &Client, window: &WindowFrames, centre_frame: u64) {
        let slot = self.ring.slot(centre_frame);
        let frames = window.frames;
        let steps = frames.saturating_sub(1);
        let slots = self.steps.frames.len() as u32;
        let first_slot = self.steps.slot(window.first);
        let step_stats_stride = StepCache::word_stride(self.steps.stats_stride_bytes);
        let step_cost_stride = StepCache::word_stride(self.steps.cost_stride_bytes);
        let level = &LEVELS[0];
        let grid = PassGrid::for_level(self.width, self.height, level);
        let level_blocks = grid.blocks() as u32;

        // Lag 1 takes the centre's first slice.
        let span = self.ring.layout().span();
        let stats_offset = self.ring.stats_offset(slot, 1) as u64;
        let ring_stats = self.ring.stats.clone().offset_start(stats_offset);
        let stats_stride = (self.ring.layout().stats_stride_bytes / size_of::<u32>() as u64) as u32;
        let ring_stats_len = (span * stats_stride) as usize;
        let step_stats_len = (slots * step_stats_stride) as usize;
        let step_costs_len = (slots * step_cost_stride) as usize;
        let centre_index = (centre_frame - window.first) as u32;
        let block_pixels = level.block * level.block;

        unsafe {
            let step_stats_arg = BufferArg::from_raw_parts(self.steps.stats.clone(), step_stats_len);
            let step_costs_arg = BufferArg::from_raw_parts(self.steps.costs.clone(), step_costs_len);
            let step_unrelated_arg = BufferArg::from_raw_parts(self.steps.unrelated.clone(), step_costs_len);
            let step_parts_arg = BufferArg::from_raw_parts(self.steps.parts.clone(), step_costs_len);
            let ring_stats_arg = BufferArg::from_raw_parts(ring_stats, ring_stats_len);
            let pooled_arg = BufferArg::from_raw_parts(self.pooled.clone(), POOLED_WORDS as usize);

            pass_cut_flags::launch_unchecked(
                client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(CUT_UNITS),
                step_stats_arg,
                step_costs_arg,
                step_unrelated_arg,
                step_parts_arg,
                ring_stats_arg,
                pooled_arg,
                steps,
                first_slot,
                slots,
                step_stats_stride,
                step_cost_stride,
                level_blocks,
                centre_index,
                frames,
                span,
                stats_stride,
                self.params.cut_share,
                self.params.cut_factor,
                self.params.cut_mismatch,
                self.params.cut_part_factor,
                block_pixels,
            );
        }
    }
}
