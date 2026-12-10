use crate::gpu::parity::{assert_bits_eq, assert_field_parity, cubecl_client};
use crate::gpu::{GpuClient, GpuError, WORD_BYTES};
use crate::motion::gpu::pass::cut::{CutWindow, GpuCutOutputs, GpuStepCache, run_cut_flags};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::kernels::{MAX_WINDOW_STEPS, POOLED_WORDS};
use crate::motion::pass::params::{LEVELS, PassParams};
use crate::motion::pass::tests::run_kernels::{
    CutCase,
    GpuCuts,
    RING_STATS_STRIDE,
    STEP_STATS_STRIDE,
    check_cut_flags_match_host,
    cut_cases,
    gpu_cut_flags,
    slice_cut_words,
};
use crate::motion::tests::gpu::MOTION_PARITY_SIZES;
use crate::testing::test_gpu_client;

/// The reach of each wide parity window, one per size of [MOTION_PARITY_SIZES].
const WIDE_REACHES: [u32; 3] = [2, 8, 3];

/// The quick `v` of every pair of a wide window but the repeat.
const WIDE_V: f32 = 1.0e-4;

/// The quick `v` of the repeat pair of a wide window, far below a quarter of the others.
const REPEAT_V: f32 = 1.0e-7;

/// The multiplier of the hash behind [hashed_unit], 2^32 over the golden ratio.
const GOLDEN_RATIO_HASH: u32 = 2_654_435_761;

/// The cut flags of `case` on rust-gpu.
fn rust_gpu_cut_flags(client: &GpuClient, case: &CutCase, params: &PassParams) -> GpuCuts {
    let words = case.words();
    let stats = client.upload_read_only(&words.stats).expect("upload the stats");
    let costs = client.upload_read_only(&words.costs).expect("upload the costs");
    let unrelated = client
        .upload_read_only(&words.unrelated)
        .expect("upload the energies");
    let parts = client
        .upload_read_only(&words.parts)
        .expect("upload the part energies");
    let ring = client.upload(&words.ring).expect("upload the ring stats");
    let pooled_words = [f32::NAN; POOLED_WORDS as usize];
    let pooled = client.upload(&pooled_words).expect("upload the pooled stats");

    let cache = GpuStepCache {
        stats: &stats,
        costs: &costs,
        unrelated: &unrelated,
        parts: &parts,
        slots: words.slots,
        stats_stride: STEP_STATS_STRIDE,
        cost_stride: words.cost_stride,
        level_blocks: words.blocks,
    };
    let window = CutWindow {
        first_slot: case.first_slot,
        frames: words.steps + 1,
        centre_index: case.centre_index,
    };
    let ring_bytes = u64::from(words.span * RING_STATS_STRIDE) * WORD_BYTES;
    let outputs = GpuCutOutputs {
        ring_stats: ring.range(0, ring_bytes),
        stats_stride: RING_STATS_STRIDE,
        span: words.span,
        pooled: &pooled,
    };
    let queued = run_cut_flags(client, &cache, &window, &outputs, params);
    queued.expect("the cut flags queue");

    let ring_words: Vec<u32> = client.read(&ring).expect("read the ring stats");
    let slices = slice_cut_words(&ring_words, words.span);
    let pooled = client.read(&pooled).expect("read the pooled stats");

    GpuCuts { slices, pooled }
}

fn cut_flags_with_test_client(case: &CutCase, params: &PassParams) -> GpuCuts {
    let client = test_gpu_client();

    rust_gpu_cut_flags(&client, case, params)
}

#[test]
fn cut_flags_match_host_on_rust_gpu() {
    check_cut_flags_match_host(cut_flags_with_test_client);
}

/// A value between 0 and 1 drawn from `seed` and `index`.
fn hashed_unit(seed: u32, index: u32) -> f32 {
    let mixed = index.wrapping_add(seed).wrapping_mul(GOLDEN_RATIO_HASH);
    let top = mixed >> 8;

    top as f32 / (1 << 24) as f32
}

/// The level-1 blocks of a `width` by `height` frame.
fn level1_blocks(width: u32, height: u32) -> u32 {
    let grid = PassGrid::for_level(width, height, &LEVELS[0]);

    grid.blocks() as u32
}

/// A window of `2 * reach` pairs over `blocks` level-1 blocks, centred, with a repeat at pair 1
/// and a cut at the pair after the centre.
///
/// No pair but the cut costs past the grain bound, and most of the cut's blocks do.
///
/// Every value is drawn from `seed`, so blocks sit on both sides of every threshold.
fn wide_case(blocks: u32, reach: u32, seed: u32) -> CutCase {
    let steps = 2 * reach;
    let cut_step = reach;

    let mut quick = Vec::with_capacity(steps as usize);
    let mut costs = Vec::with_capacity(steps as usize);
    let mut unrelated = Vec::with_capacity(steps as usize);
    let mut parts = Vec::with_capacity(steps as usize);
    for step in 0..steps {
        let pair_seed = seed + step * blocks * 4;
        let quick_v = if step == 1 { REPEAT_V } else { WIDE_V };
        let area = 2.0 + hashed_unit(pair_seed, 0);
        let cost_scale = if step == cut_step { 40.0 } else { 3.0 };

        let pair_costs: Vec<f32> = (0..blocks)
            .map(|block| cost_scale * hashed_unit(pair_seed, block))
            .collect();
        let pair_unrelated: Vec<f32> = (0..blocks)
            .map(|block| 60.0 * hashed_unit(pair_seed, blocks + block))
            .collect();
        let pair_parts: Vec<f32> = (0..blocks)
            .map(|block| hashed_unit(pair_seed, 2 * blocks + block) - 0.1)
            .collect();

        quick.push((quick_v, area));
        costs.push(pair_costs);
        unrelated.push(pair_unrelated);
        parts.push(pair_parts);
    }

    CutCase {
        name: "wide window",
        quick,
        costs,
        unrelated,
        parts: Some(parts),
        centre_index: reach,
        reach,
        first_slot: seed % steps,
    }
}

/// The cut cases, then one wide window per parity size.
fn parity_cases() -> Vec<CutCase> {
    let mut cases = cut_cases();
    let sizes = MOTION_PARITY_SIZES.iter().zip(WIDE_REACHES);
    for (index, ((width, height), reach)) in sizes.enumerate() {
        let blocks = level1_blocks(*width, *height);
        let case = wide_case(blocks, reach, 17 + index as u32);
        cases.push(case);
    }

    cases
}

#[test]
fn wide_windows_reach_the_largest_window() {
    let largest = WIDE_REACHES.iter().max().copied();

    assert_eq!(largest, Some(MAX_WINDOW_STEPS / 2));
}

#[test]
fn cut_flags_match_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();
    let params = PassParams::default();

    for case in parity_cases() {
        let expected = gpu_cut_flags(&cubecl, &case, &params);
        let got = rust_gpu_cut_flags(&gpu, &case, &params);

        let name = case.name;
        let blocks = case.costs[0].len();
        let slices_label = format!("{name} over {blocks} blocks: slice cuts");
        assert_bits_eq(&slices_label, &expected.slices, &got.slices);

        let pooled_label = format!("{name} over {blocks} blocks: pooled stats");
        assert_field_parity(api, &pooled_label, &expected.pooled, &got.pooled, POOLED_WORDS);
    }
}

#[test]
fn a_centre_past_the_window_is_refused() {
    let gpu = test_gpu_client();
    let cases = cut_cases();
    let words = cases[0].words();
    let stats = gpu.upload(&words.stats).expect("upload the stats");
    let costs = gpu.upload(&words.costs).expect("upload the costs");
    let unrelated = gpu.upload(&words.unrelated).expect("upload the energies");
    let parts = gpu.upload(&words.parts).expect("upload the part energies");
    let ring = gpu.upload(&words.ring).expect("upload the ring stats");
    let pooled_bytes = u64::from(POOLED_WORDS) * WORD_BYTES;
    let pooled = gpu.alloc(pooled_bytes).expect("allocate the pooled stats");

    let cache = GpuStepCache {
        stats: &stats,
        costs: &costs,
        unrelated: &unrelated,
        parts: &parts,
        slots: words.slots,
        stats_stride: STEP_STATS_STRIDE,
        cost_stride: words.cost_stride,
        level_blocks: words.blocks,
    };
    let frames = words.steps + 1;
    let window = CutWindow {
        first_slot: 0,
        frames,
        centre_index: frames,
    };
    let outputs = GpuCutOutputs {
        ring_stats: ring.whole(),
        stats_stride: RING_STATS_STRIDE,
        span: words.span,
        pooled: &pooled,
    };
    let params = PassParams::default();
    let queued = run_cut_flags(&gpu, &cache, &window, &outputs, &params);

    let refused = matches!(
        queued,
        Err(GpuError::LaunchMismatch {
            what: "frames up to the centre",
            ..
        })
    );
    assert!(refused, "a centre past the window queued, {queued:?}");
}

#[test]
fn wide_windows_cut_after_the_centre_alone() {
    let gpu = test_gpu_client();
    let params = PassParams::default();
    let sizes = MOTION_PARITY_SIZES.iter().zip(WIDE_REACHES);

    for (index, ((width, height), reach)) in sizes.enumerate() {
        let blocks = level1_blocks(*width, *height);
        let case = wide_case(blocks, reach, 17 + index as u32);
        let cuts = rust_gpu_cut_flags(&gpu, &case, &params);

        // The later lags take the first slices.
        let uncut = vec![0; reach as usize];
        let mut expected = vec![1; reach as usize];
        expected.extend(uncut);
        assert_eq!(cuts.slices, expected, "{width}x{height}: slice cuts");
        assert_eq!(cuts.pooled[2], 1.0, "{width}x{height}: nothing pooled");
    }
}
