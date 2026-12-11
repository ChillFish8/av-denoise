use super::fixtures::{GRAIN_SIGMA, add, fbm_frames, grain};
use super::reference::{Plane, VectorField, host_unrelated_energy};
use super::run_reference::{HostCuts, HostSteps, host_cut_flags, host_extrapolated_seeds};
use crate::motion::pass::constants::UNRELATED_PART;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{FINE, LEVELS, PassParams};
use crate::motion::pass::ring::{lag_slice, window_lags};

/// The stats stride of the cut tests, wider than the pair stats so a wrong stride shows.
pub(super) const STEP_STATS_STRIDE: u32 = 8;

/// The ring stats stride of the cut tests.
pub(super) const RING_STATS_STRIDE: u32 = 6;

/// The level-1 blocks of each synthetic pair.
const CUT_BLOCKS: u32 = 40;

/// The padding after each pair's costs, so a wrong cost stride shows.
const COST_PADDING: u32 = 3;

/// The cut word of a ring stats slice.
const CUT_WORD: u32 = 4;

/// A fine field whose vectors change across the frame and run negative.
pub(super) fn varied_field(grid: &PassGrid, seed: i32) -> VectorField {
    let mut vectors = Vec::with_capacity(grid.blocks() as usize);
    for block_y in 0..grid.blocks_y as i32 {
        for block_x in 0..grid.blocks_x as i32 {
            let vector_x = (block_x * 7 + block_y * 3 + seed) % 23 - 11;
            let vector_y = (block_x * 5 - block_y * 11 + seed * 2) % 19 - 9;
            vectors.push([vector_x, vector_y]);
        }
    }

    VectorField {
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        vectors,
    }
}

/// Extrapolates level 1's seeds of a `width` by `height` frame on the GPU, from the fine field
/// `previous` and, when given, `before`.
pub(super) type SeedRunner = fn(&VectorField, Option<&VectorField>, u32, u32) -> VectorField;

/// Writes one lag's stats words over `own` with the window's `pooled` quick stats on the GPU.
pub(super) type PoolRunner = fn(&[f32], &[f32]) -> Vec<f32>;

pub(super) fn check_extrapolated_seeds_match_host(run: SeedRunner) {
    let (width, height) = (200, 136);
    let fine_grid = PassGrid::for_level(width, height, &FINE);
    let previous = varied_field(&fine_grid, 4);
    let before = varied_field(&fine_grid, 9);

    for has_before in [false, true] {
        let before_field = has_before.then_some(&before);
        let gpu = run(&previous, before_field, width, height);
        let host = host_extrapolated_seeds(&previous, before_field, width, height);
        assert_eq!(gpu, host, "has_before {has_before}");

        let negative = gpu.vectors.iter().flatten().any(|word| *word < 0);
        assert!(negative, "has_before {has_before}: no seed runs negative");
    }
}

/// A synthetic window for the cut kernel, each pair's quick `(v, area)`, level-1 costs, level-1
/// unrelated energies and least part energies.
///
/// A pair across a cut costs about its unrelated energy, so most cases give each pair the cost of
/// three quarters of its blocks.
pub(super) struct CutCase {
    /// The name a mismatch is reported under.
    pub name: &'static str,
    /// Each pair's quick `v` and `area`.
    pub quick: Vec<(f32, f32)>,
    /// Each pair's level-1 costs, the same block count for every pair.
    pub costs: Vec<Vec<f32>>,
    /// Each pair's level-1 unrelated energies.
    pub unrelated: Vec<Vec<f32>>,
    /// Each pair's least part energies, or each block's share of its unrelated energy when `None`.
    pub parts: Option<Vec<Vec<f32>>>,
    /// The position of the centre frame in the window.
    pub centre_index: u32,
    /// The frames the ring reaches either side of a centre.
    pub reach: u32,
    /// The cache slot of the window's first pair.
    pub first_slot: u32,
}

/// A cut case's pair cache and ring stats as the cut kernel reads and writes them.
///
/// Every word no pair of the window fills is NaN, and every ring stats word is `u32::MAX`.
pub(super) struct CutWords {
    /// The pair stats, [STEP_STATS_STRIDE] words per cache slot.
    pub stats: Vec<f32>,
    /// The level-1 costs, `cost_stride` words per cache slot.
    pub costs: Vec<f32>,
    /// The level-1 unrelated energies, laid out as `costs`.
    pub unrelated: Vec<f32>,
    /// The least part energies, laid out as `costs`.
    pub parts: Vec<f32>,
    /// The ring stats of one centre, [RING_STATS_STRIDE] words per slice.
    pub ring: Vec<u32>,
    /// The cache slots, one per pair of the widest window.
    pub slots: u32,
    /// The words between two cache slots' costs.
    pub cost_stride: u32,
    /// The level-1 blocks of each pair.
    pub blocks: u32,
    /// The adjacent pairs of the window.
    pub steps: u32,
    /// The ring slices of one centre.
    pub span: u32,
}

/// Every block of a pair at `cost`, with every fourth block at `cost * 0.1`.
fn pair_costs(cost: f32) -> Vec<f32> {
    (0..CUT_BLOCKS)
        .map(|block| if block % 4 == 0 { cost * 0.1 } else { cost })
        .collect()
}

/// Every block of a pair at the unrelated energy `energy`.
fn pair_energy(energy: f32) -> Vec<f32> {
    vec![energy; CUT_BLOCKS as usize]
}

/// A pair whose first half of blocks lies in flat bars at 0, and whose other half is at `value`.
fn barred(value: f32) -> Vec<f32> {
    (0..CUT_BLOCKS)
        .map(|block| if block < CUT_BLOCKS / 2 { 0.0 } else { value })
        .collect()
}

impl CutCase {
    fn part_energies(&self) -> Vec<Vec<f32>> {
        if let Some(parts) = &self.parts {
            return parts.clone();
        }

        let level = &LEVELS[0];
        let block_pixels = (level.block * level.block) as f32;
        let part_share = (UNRELATED_PART * UNRELATED_PART) as f32 / block_pixels;
        self.unrelated
            .iter()
            .map(|energies| energies.iter().map(|energy| energy * part_share).collect())
            .collect()
    }

    fn host_cuts(&self, params: &PassParams) -> HostCuts {
        let frames = self.quick.len() + 1;
        let lags = window_lags(self.centre_index, frames as u32);
        let centre_index = self.centre_index as usize;
        let parts = self.part_energies();
        let measures = HostSteps {
            quick: &self.quick,
            costs: &self.costs,
            unrelated: &self.unrelated,
            parts: &parts,
        };

        host_cut_flags(&measures, centre_index, frames, &lags, params)
    }

    /// The case's pair cache, each pair in its slot from `first_slot` on.
    pub(super) fn words(&self) -> CutWords {
        let steps = self.quick.len() as u32;
        let slots = 2 * self.reach;
        let blocks = self.costs[0].len() as u32;
        let cost_stride = blocks + COST_PADDING;
        let span = 2 * self.reach;

        let mut stats = vec![f32::NAN; (slots * STEP_STATS_STRIDE) as usize];
        let mut costs = vec![f32::NAN; (slots * cost_stride) as usize];
        let mut unrelated = vec![f32::NAN; (slots * cost_stride) as usize];
        let mut parts = vec![f32::NAN; (slots * cost_stride) as usize];
        let case_parts = self.part_energies();
        for (step, (quick, pair_costs)) in self.quick.iter().zip(&self.costs).enumerate() {
            let slot = (self.first_slot + step as u32) % slots;
            let stats_base = (slot * STEP_STATS_STRIDE) as usize;
            stats[stats_base] = quick.0;
            stats[stats_base + 1] = quick.1;

            let cost_base = (slot * cost_stride) as usize;
            let cost_end = cost_base + blocks as usize;
            costs[cost_base..cost_end].copy_from_slice(pair_costs);
            unrelated[cost_base..cost_end].copy_from_slice(&self.unrelated[step]);
            parts[cost_base..cost_end].copy_from_slice(&case_parts[step]);
        }

        CutWords {
            stats,
            costs,
            unrelated,
            parts,
            ring: vec![u32::MAX; (span * RING_STATS_STRIDE) as usize],
            slots,
            cost_stride,
            blocks,
            steps,
            span,
        }
    }
}

/// What the cut kernel wrote, the cut word of each ring slice and the pooled words.
pub(super) struct GpuCuts {
    /// The cut word of each ring slice.
    pub slices: Vec<u32>,
    /// The pooled `quick_v`, `quick_area` and 1 when any pair pooled.
    pub pooled: Vec<f32>,
}

/// Runs a cut case's window through the cut kernel on the GPU with `params`.
pub(super) type CutRunner = fn(&CutCase, &PassParams) -> GpuCuts;

/// The cut word of each of `span` ring slices in `ring`, [RING_STATS_STRIDE] words apart.
pub(super) fn slice_cut_words(ring: &[u32], span: u32) -> Vec<u32> {
    (0..span)
        .map(|slice| ring[(slice * RING_STATS_STRIDE + CUT_WORD) as usize])
        .collect()
}

/// The cut word each of `span` ring slices holds, from the cuts of the window's `lags`.
///
/// A slice no lag takes reads as cut.
fn slice_cuts(lags: &[i32], cuts: &[u32], span: u32) -> Vec<u32> {
    let mut slices = vec![1; span as usize];
    for (lag, cut) in lags.iter().zip(cuts) {
        let slice = lag_slice(*lag, span);
        slices[slice as usize] = *cut;
    }

    slices
}

fn assert_cuts_match(gpu: &GpuCuts, host: &HostCuts, lags: &[i32], span: u32, name: &str) {
    let expected = slice_cuts(lags, &host.lags, span);
    assert_eq!(gpu.slices, expected, "{name}: slice cuts");

    match host.pooled {
        Some((host_v, host_area)) => {
            assert_eq!(gpu.pooled[2], 1.0, "{name}: nothing pooled");
            let v_gap = (gpu.pooled[0] - host_v).abs();
            assert!(v_gap <= host_v.abs() * 1e-6, "{name}: pooled v");

            let area_gap = (gpu.pooled[1] - host_area).abs();
            assert!(area_gap <= host_area.abs() * 1e-6, "{name}: pooled area");
        },
        None => assert_eq!(gpu.pooled[2], 0.0, "{name}: a pair pooled"),
    }
}

pub(super) fn cut_cases() -> Vec<CutCase> {
    vec![
        // Pair 3 is judged against pair 1, as pair 2 repeats.
        CutCase {
            name: "repeat skipped as reference",
            quick: vec![(1e-4, 2.0), (1e-4, 2.2), (1e-7, 9.0), (1.2e-4, 2.4)],
            costs: vec![pair_costs(0.5), pair_costs(0.5), pair_costs(0.0), pair_costs(1.0)],
            unrelated: vec![
                pair_energy(0.5),
                pair_energy(0.5),
                pair_energy(0.0),
                pair_energy(1.0),
            ],
            parts: None,
            centre_index: 2,
            reach: 2,
            first_slot: 3,
        },
        // The first pair has no earlier pair and is judged against the later one, and the cut
        // leaves no pair to pool.
        CutCase {
            name: "stream start takes the later reference",
            quick: vec![(1e-4, 2.0), (2e-4, 2.5)],
            costs: vec![pair_costs(10.0), pair_costs(0.5)],
            unrelated: vec![pair_energy(10.0), pair_energy(0.5)],
            parts: None,
            centre_index: 0,
            reach: 2,
            first_slot: 1,
        },
        CutCase {
            name: "cut before the centre",
            quick: vec![
                (1e-3, 4.0),
                (1e-4, 2.0),
                (1.1e-4, 2.1),
                (1.2e-4, 2.3),
                (0.9e-4, 1.9),
                (1.05e-4, 2.2),
            ],
            costs: vec![
                pair_costs(50.0),
                pair_costs(0.5),
                pair_costs(0.5),
                pair_costs(0.5),
                pair_costs(0.5),
                pair_costs(0.5),
            ],
            unrelated: vec![
                pair_energy(50.0),
                pair_energy(0.5),
                pair_energy(0.5),
                pair_energy(0.5),
                pair_energy(0.5),
                pair_energy(0.5),
            ],
            parts: None,
            centre_index: 3,
            reach: 3,
            first_slot: 4,
        },
        // Both pairs next to the centre repeat and both outer pairs are cut, so no pair pools.
        CutCase {
            name: "every pair ineligible",
            quick: vec![(1e-4, 2.0), (1e-8, 9.0), (1e-8, 9.0), (1.1e-4, 2.2)],
            costs: vec![
                pair_costs(50.0),
                pair_costs(0.0),
                pair_costs(0.0),
                pair_costs(50.0),
            ],
            unrelated: vec![
                pair_energy(50.0),
                pair_energy(0.0),
                pair_energy(0.0),
                pair_energy(50.0),
            ],
            parts: None,
            centre_index: 2,
            reach: 2,
            first_slot: 1,
        },
        // Grain-free pairs whose costs sit far below the noise floor.
        CutCase {
            name: "grain-free pairs",
            quick: vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
            costs: vec![
                pair_costs(1e-4),
                pair_costs(1e-4),
                pair_costs(1e-4),
                pair_costs(1e-4),
            ],
            unrelated: vec![
                pair_energy(1e-4),
                pair_energy(1e-4),
                pair_energy(1e-4),
                pair_energy(1e-4),
            ],
            parts: None,
            centre_index: 2,
            reach: 2,
            first_slot: 0,
        },
        // A stream start window holds lags 1 to 4, and the cut after frame 2 cuts lags 3 and 4.
        CutCase {
            name: "off-centre window at the start",
            quick: vec![(1e-4, 2.0), (1.1e-4, 2.1), (1.2e-4, 2.3), (0.9e-4, 1.9)],
            costs: vec![
                pair_costs(0.5),
                pair_costs(0.5),
                pair_costs(50.0),
                pair_costs(0.5),
            ],
            unrelated: vec![
                pair_energy(0.5),
                pair_energy(0.5),
                pair_energy(50.0),
                pair_energy(0.5),
            ],
            parts: None,
            centre_index: 0,
            reach: 2,
            first_slot: 2,
        },
        // A stream end window holds lags -4 to -1, and the cut after frame 0 cuts lag -4.
        CutCase {
            name: "off-centre window at the end",
            quick: vec![(1e-4, 2.0), (1.1e-4, 2.1), (1.2e-4, 2.3), (0.9e-4, 1.9)],
            costs: vec![
                pair_costs(50.0),
                pair_costs(0.5),
                pair_costs(0.5),
                pair_costs(0.5),
            ],
            unrelated: vec![
                pair_energy(50.0),
                pair_energy(0.5),
                pair_energy(0.5),
                pair_energy(0.5),
            ],
            parts: None,
            centre_index: 4,
            reach: 2,
            first_slot: 1,
        },
        // Every block costs far above the grain. Pairs whose costs sit far below unrelated content,
        // as a moving actor's do, are not cut, and pair 2 is.
        CutCase {
            name: "matches well below unrelated content",
            quick: vec![(1e-4, 2.0), (1.1e-4, 2.1), (1.2e-4, 2.3), (0.9e-4, 1.9)],
            costs: vec![
                pair_costs(50.0),
                pair_costs(50.0),
                pair_costs(50.0),
                pair_costs(50.0),
            ],
            unrelated: vec![
                pair_energy(1000.0),
                pair_energy(1000.0),
                pair_energy(80.0),
                pair_energy(1000.0),
            ],
            parts: None,
            centre_index: 2,
            reach: 2,
            first_slot: 0,
        },
        // Half of pair 2's blocks lie in flat bars that cannot show a cut, and every other block
        // of the pair is cut.
        CutCase {
            name: "bars hold a cut",
            quick: vec![(1e-4, 2.0), (1.1e-4, 2.1), (1.2e-4, 2.3), (0.9e-4, 1.9)],
            costs: vec![pair_costs(0.5), pair_costs(0.5), barred(50.0), pair_costs(0.5)],
            unrelated: vec![pair_energy(0.5), pair_energy(0.5), barred(50.0), pair_energy(0.5)],
            parts: None,
            centre_index: 2,
            reach: 2,
            first_slot: 1,
        },
        // Every block of pair 2 differs from unrelated content, but half of them hold flat parts
        // that both frames share, as blocks over a bar's edge do.
        CutCase {
            name: "shared flat parts hold a cut",
            quick: vec![(1e-4, 2.0), (1.1e-4, 2.1), (1.2e-4, 2.3), (0.9e-4, 1.9)],
            costs: vec![pair_costs(0.5), pair_costs(0.5), barred(50.0), pair_costs(0.5)],
            unrelated: vec![
                pair_energy(0.5),
                pair_energy(0.5),
                pair_energy(50.0),
                pair_energy(0.5),
            ],
            parts: Some(vec![
                pair_energy(0.01),
                pair_energy(0.01),
                barred(1.0),
                pair_energy(0.01),
            ]),
            centre_index: 2,
            reach: 2,
            first_slot: 1,
        },
    ]
}

pub(super) fn check_cut_flags_match_host(run: CutRunner) {
    let params = PassParams::default();

    for case in cut_cases() {
        let frames = case.quick.len() + 1;
        let lags = window_lags(case.centre_index, frames as u32);
        let host = case.host_cuts(&params);
        let gpu = run(&case, &params);
        let span = 2 * case.reach;

        assert_cuts_match(&gpu, &host, &lags, span, case.name);
    }
}

#[test]
fn cut_cases_read_as_intended() {
    let params = PassParams::default();
    let expected: [(&[u32], bool); 10] = [
        (&[0, 0, 0, 0], true),
        (&[1, 1], false),
        (&[1, 0, 0, 0, 0, 0], true),
        (&[1, 0, 0, 1], false),
        (&[0, 0, 0, 0], true),
        (&[0, 0, 1, 1], true),
        (&[1, 0, 0, 0], true),
        (&[0, 0, 1, 1], true),
        (&[0, 0, 1, 1], true),
        (&[0, 0, 1, 1], true),
    ];

    for (case, (lag_cuts, pooled)) in cut_cases().iter().zip(expected) {
        let host = case.host_cuts(&params);

        assert_eq!(host.lags, lag_cuts, "{}", case.name);
        assert_eq!(host.pooled.is_some(), pooled, "{}", case.name);
    }
}

pub(super) fn check_unpooled_lags_keep_their_own_quick_stats(run: PoolRunner) {
    let own = [3e-5f32, 4.5, 2e-5, 3.0, 0.0];
    let nothing_pooled = [1e-4f32, 2.0, 0.0];

    let words = run(&own, &nothing_pooled);

    assert_eq!(words, own);
}

pub(super) fn check_pooled_lags_take_the_pooled_quick_stats(run: PoolRunner) {
    let own = [3e-5f32, 4.5, 2e-5, 3.0, 0.0];
    let pooled = [1e-4f32, 2.0, 1.0];

    let words = run(&own, &pooled);

    assert_eq!(words, [1e-4f32, 2.0, 2e-5, 3.0, 0.0]);
}

/// A frame pair's level-1 guides and the unrelated energies of one field over them.
pub(super) struct UnrelatedRun {
    /// The centre frame's level-1 guide.
    pub centre: Plane,
    /// The neighbour frame's level-1 guide.
    pub neighbour: Plane,
    /// Each block's unrelated energy.
    pub energies: Vec<f32>,
    /// The least unrelated energy over each block's parts.
    pub part_energies: Vec<f32>,
}

/// Builds the level-1 guides of a frame pair on the GPU and measures the unrelated energy of a
/// level-1 field over them.
pub(super) type UnrelatedRunner = fn(&Plane, &Plane, &VectorField) -> UnrelatedRun;

pub(super) fn check_unrelated_energy_matches_host(runner: UnrelatedRunner) {
    let (width, height) = (200, 136);
    let level = &LEVELS[0];
    let plates = fbm_frames(width, height, &[(0, 0), (900, -600)]);
    let frames: Vec<_> = plates
        .iter()
        .enumerate()
        .map(|(index, plate)| {
            let frame_grain = grain(width, height, GRAIN_SIGMA, 0.0, 800 + index as u32);
            add(plate, &frame_grain)
        })
        .collect();
    let grid = PassGrid::for_level(width, height, level);
    let field = varied_field(&grid, 3);

    let run = runner(&frames[0], &frames[1], &field);

    let host = host_unrelated_energy(&run.centre, &run.neighbour, &field, level);
    assert_close(&run.energies, &host.energies, "energy");
    assert_close(&run.part_energies, &host.part_energies, "part energy");
}

fn assert_close(gpu: &[f32], host: &[f32], what: &str) {
    assert_eq!(gpu.len(), host.len());
    for (block, (gpu_value, host_value)) in gpu.iter().zip(host).enumerate() {
        let gap = (gpu_value - host_value).abs();
        assert!(
            gap <= host_value.abs() * 1e-3,
            "{what} of block {block}: gpu {gpu_value} host {host_value}"
        );
    }
}
