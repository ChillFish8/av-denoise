use cubecl::prelude::*;

use super::match_runner::GpuRunner;
use super::{MOTION_PARITY_SIZES, UNWRITTEN, hashed_values, shared_align};
use crate::engine::align::StorageAlign;
#[cfg(feature = "vulkan")]
use crate::gpu::SubgroupSizes;
use crate::gpu::parity::{assert_bits_eq, assert_sum_parity, cubecl_client, is_bit_exact, read_cubecl};
use crate::gpu::shader_index::{
    MC_BLOCK_MATCH_COARSE_DEEP,
    MC_BLOCK_MATCH_COARSE_REFIT,
    MC_BLOCK_MATCH_COARSE_SERIAL_PROBE,
    MC_BLOCK_MATCH_FINE_REFINE,
    MC_BLOCK_MATCH_FINE_SAD,
    MC_BLOCK_MATCH_FINE_SAD_MODEL,
    MC_BLOCK_MATCH_FINE_SERIAL_PROBE,
};
use crate::gpu::{GpuApi, GpuClient, KernelEntry};
use crate::motion::block_match::coarse_level;
use crate::motion::gpu::block_match::{
    GpuMatchTargets,
    coarse_variant,
    fine_variant,
    run_block_search as gpu_block_search,
    run_seeded_refine as gpu_seeded_refine,
};
use crate::motion::kernels::tests::argmin::{
    Content,
    FINE_SHAPES,
    PRODUCER_SHAPE,
    check_coarse_matches_the_serial_scan,
    check_fine_matches_the_serial_scan,
};
use crate::motion::tests::block_match::{
    check_coarse_flat_region_tie_resolves_to_zero_motion,
    check_fine_argmin_finds_clean_shift,
    check_fine_exact_sad_uniform_mismatch,
    check_fine_flat_region_tie_resolves_to_zero_motion,
};
use crate::motion::tests::runner::{
    COARSE_PROFILES,
    CoarseJob,
    CoarseShape,
    CubeclRunner,
    MatchRunner,
    REFIT_PROFILE,
};
use crate::motion::{
    AFFINE_WORDS,
    MatchTargets,
    MotionCtx,
    level_dims,
    pyramid_slot_pixels,
    run_block_search,
    run_seeded_refine,
};
use crate::testing::test_gpu_client;

/// The subgroup size the serial probe entry pins, wider than its 32-thread workgroup.
#[cfg(feature = "vulkan")]
const PROBE_SUBGROUP_SIZE: u32 = 64;

/// The radius the motion refine searches around its seed.
const REFINE_RADIUS: u32 = 1;

/// Neighbours each parity launch matches.
const NEIGHBOURS: usize = 3;

/// The frame slot each neighbour's frame sits in, out of order so a wrong slot lookup shows.
const NEIGHBOUR_SLOTS: [u32; NEIGHBOURS] = [2, 0, 3];

/// The frame slot the centre frame sits in.
const CENTRE_SLOT: u32 = 1;

/// Frame slots in the pyramid, the centre's included.
const FRAME_COUNT: u32 = NEIGHBOURS as u32 + 1;

/// How far each neighbour's content moves at full resolution.
const SHIFTS: [(i32, i32); NEIGHBOURS] = [(20, 0), (-6, 3), (2, -1)];

/// Each neighbour's camera model.
///
/// The first predicts a pan beyond the search's reach, the second no motion, and the third motion
/// the search reaches anyway.
const PREDICTIONS: [[f32; AFFINE_WORDS as usize]; NEIGHBOURS] = [
    [1.0, 0.0, 0.0, 1.0, 20.0, 0.0],
    [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 1.0, 2.0, -1.0],
];

/// The value every pyramid word outside a frame holds.
const POISON: f32 = 1.0e3;

#[test]
fn block_match_fine_exact_sad_uniform_mismatch_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_fine_exact_sad_uniform_mismatch(&runner);
}

#[test]
fn block_match_fine_argmin_finds_clean_shift_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_fine_argmin_finds_clean_shift(&runner);
}

#[test]
fn block_match_fine_flat_region_tie_resolves_to_zero_motion_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_fine_flat_region_tie_resolves_to_zero_motion(&runner);
}

#[test]
fn block_match_coarse_flat_region_tie_resolves_to_zero_motion_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_coarse_flat_region_tie_resolves_to_zero_motion(&runner);
}

#[test]
fn fine_argmin_matches_the_serial_scan_on_flat_frames_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_fine_matches_the_serial_scan(&runner, Content::Flat, &FINE_SHAPES);
}

#[test]
fn fine_argmin_matches_the_serial_scan_on_periodic_frames_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_fine_matches_the_serial_scan(&runner, Content::Periodic, &FINE_SHAPES);
}

#[test]
fn fine_argmin_matches_the_serial_scan_on_textured_frames_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_fine_matches_the_serial_scan(&runner, Content::Textured, &FINE_SHAPES);
}

#[test]
fn coarse_argmin_matches_the_serial_scan_on_flat_frames_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_coarse_matches_the_serial_scan(&runner, Content::Flat, &COARSE_PROFILES);
}

#[test]
fn coarse_argmin_matches_the_serial_scan_on_periodic_frames_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_coarse_matches_the_serial_scan(&runner, Content::Periodic, &COARSE_PROFILES);
}

#[test]
fn coarse_argmin_matches_the_serial_scan_on_textured_frames_on_rust_gpu() {
    let runner = GpuRunner::new();
    check_coarse_matches_the_serial_scan(&runner, Content::Textured, &COARSE_PROFILES);
}

/// The probe entry runs the producer's fine search on a subgroup wider than its workgroup, which
/// forces the serial scan.
#[test]
fn argmin_serial_fallback_matches_on_rust_gpu() {
    let probe = &MC_BLOCK_MATCH_FINE_SERIAL_PROBE;
    let runner = GpuRunner::with_fine_entry(probe);
    let client = runner.client();
    if !probe_can_run(client, probe) {
        return;
    }

    for content in [Content::Flat, Content::Periodic, Content::Textured] {
        check_fine_matches_the_serial_scan(&runner, content, &[PRODUCER_SHAPE]);
    }
}

/// The probe entry runs the refit coarse search on a subgroup wider than its workgroup, which
/// forces the serial scan.
#[test]
fn coarse_argmin_serial_fallback_matches_on_rust_gpu() {
    let probe = &MC_BLOCK_MATCH_COARSE_SERIAL_PROBE;
    let runner = GpuRunner::with_coarse_entry(probe);
    let client = runner.client();
    if !probe_can_run(client, probe) {
        return;
    }

    for content in [Content::Flat, Content::Periodic, Content::Textured] {
        check_coarse_matches_the_serial_scan(&runner, content, &[REFIT_PROFILE]);
    }
}

/// Whether `client` can run `probe` on the subgroup size it pins.
///
/// A Vulkan device needs to pin wave64, and the test is skipped without it. Metal never pins a
/// size, so its probes run on the driver's width.
#[cfg_attr(
    not(feature = "vulkan"),
    expect(unused_variables, reason = "only Vulkan pins sizes")
)]
fn probe_can_run(client: &GpuClient, probe: &KernelEntry) -> bool {
    #[cfg(feature = "vulkan")]
    if client.api() == GpuApi::Vulkan {
        let sizes = client.properties().pinnable_subgroup_sizes;
        let pinned = SubgroupSizes::pinned(sizes, probe.subgroup_size);

        if pinned != Some(PROBE_SUBGROUP_SIZE) {
            let name = probe.name;
            eprintln!("skipped: {name} needs a device that can pin wave{PROBE_SUBGROUP_SIZE}");
            return false;
        }
    }

    true
}

/// One production search a parity case runs.
#[derive(Debug, Clone, Copy)]
enum ParitySearch {
    /// The camera producer's deep match, a three-level search with a wide coarse window.
    Deep,
    /// The camera producer's refit match, a two-level search around each camera model.
    Refit,
    /// The motion refine, one pixel around each seed already in the field.
    Refine,
}

const PARITY_SEARCHES: [ParitySearch; 3] = [ParitySearch::Deep, ParitySearch::Refit, ParitySearch::Refine];

impl ParitySearch {
    fn ctx(self, width: u32, height: u32, align: StorageAlign) -> MotionCtx {
        match self {
            ParitySearch::Deep => {
                let ctx = MotionCtx::new(16, 8, 4, 3, width, height, align);
                ctx.with_coarse_search(12, 2)
            },
            ParitySearch::Refit => MotionCtx::new(16, 8, 4, 2, width, height, align),
            ParitySearch::Refine => {
                let ctx = MotionCtx::new(8, 4, 4, 1, width, height, align);
                ctx.single_level(REFINE_RADIUS)
            },
        }
    }

    fn reads_predictions(self) -> bool {
        matches!(self, ParitySearch::Refit)
    }

    fn writes_sad(self) -> bool {
        !matches!(self, ParitySearch::Refine)
    }
}

/// One parity case's pyramid, field and the outputs either backend starts from.
struct ParityInputs {
    /// Every level of every frame slot, level by level.
    pyramid: Vec<f32>,
    /// The motion field before the search.
    field: Vec<i32>,
    /// Each neighbour's camera model, when the search reads them.
    predictions: Option<Vec<f32>>,
    /// The SAD output before the search, when the search writes one.
    sad: Option<Vec<f32>>,
}

/// One frame of a level, shifted by `shift` and lightly perturbed by `seed`.
fn shifted_level(base: &[f32], width: u32, height: u32, shift: (i32, i32), seed: u32) -> Vec<f32> {
    let noise = hashed_values(base.len(), seed);

    (0..width * height)
        .map(|index| {
            let x = (index % width) as i32;
            let y = (index / width) as i32;
            let source_x = (x - shift.0).clamp(0, width as i32 - 1) as u32;
            let source_y = (y - shift.1).clamp(0, height as i32 - 1) as u32;
            let source = base[(source_y * width + source_x) as usize];
            source + 0.02 * (noise[index as usize] - 0.5)
        })
        .collect()
}

/// A pyramid of [FRAME_COUNT] slots whose neighbours move by [SHIFTS], scaled to each level.
fn parity_pyramid(ctx: &MotionCtx, width: u32, height: u32) -> Vec<f32> {
    let mut pyramid = Vec::new();

    for level in 0..ctx.pyramid_levels {
        let (level_width, level_height) = level_dims(width, height, level);
        let slot_pixels = pyramid_slot_pixels(width, height, level, ctx.align) as usize;
        let pixels = (level_width * level_height) as usize;
        let scale = 1i32 << level;
        let centre = hashed_values(pixels, 0x51 + level);
        let mut slots = vec![POISON; slot_pixels * FRAME_COUNT as usize];

        let centre_start = CENTRE_SLOT as usize * slot_pixels;
        slots[centre_start..centre_start + pixels].copy_from_slice(&centre);

        for (neighbour, &slot) in NEIGHBOUR_SLOTS.iter().enumerate() {
            let (shift_x, shift_y) = SHIFTS[neighbour];
            let level_shift = (shift_x / scale, shift_y / scale);
            let seed = 0x77 + 8 * level + neighbour as u32;
            let frame = shifted_level(&centre, level_width, level_height, level_shift, seed);
            let start = slot as usize * slot_pixels;
            slots[start..start + pixels].copy_from_slice(&frame);
        }

        pyramid.extend_from_slice(&slots);
    }

    pyramid
}

fn parity_inputs(search: ParitySearch, ctx: &MotionCtx, width: u32, height: u32) -> ParityInputs {
    let pyramid = parity_pyramid(ctx, width, height);
    let mv_len = NEIGHBOURS * ctx.mv_stride() as usize;
    let field = (0..mv_len).map(|index| (index % 13) as i32 - 6).collect();
    let predictions = search.reads_predictions().then(|| PREDICTIONS.concat());
    let sad_len = 2 * NEIGHBOURS * ctx.conf_stride() as usize;
    let sad = search.writes_sad().then(|| vec![UNWRITTEN; sad_len]);

    ParityInputs {
        pyramid,
        field,
        predictions,
        sad,
    }
}

/// The field and SAD output CubeCL's production search leaves.
fn cubecl_search(
    client: &Client,
    search: ParitySearch,
    ctx: &MotionCtx,
    size: (u32, u32),
    inputs: &ParityInputs,
) -> (Vec<u32>, Vec<f32>) {
    let (width, height) = size;
    let pyramid_bytes = f32::as_bytes(&inputs.pyramid);
    let pyramid = client.create_from_slice(pyramid_bytes);
    let slot_bytes = u32::as_bytes(&NEIGHBOUR_SLOTS);
    let neighbour_slots = client.create_from_slice(slot_bytes);
    let field_bytes = i32::as_bytes(&inputs.field);
    let mv_field = client.create_from_slice(field_bytes);
    let predictions = inputs.predictions.as_ref().map(|words| {
        let bytes = f32::as_bytes(words);
        client.create_from_slice(bytes)
    });
    let sad = inputs.sad.as_ref().map(|values| {
        let bytes = f32::as_bytes(values);
        client.create_from_slice(bytes)
    });

    let targets = MatchTargets {
        pyramid: &pyramid,
        frame_count: FRAME_COUNT,
        centre_slot: CENTRE_SLOT,
        neighbour_slots: &neighbour_slots,
        neighbours: NEIGHBOURS as u32,
        mv_field: &mv_field,
        mv_len: inputs.field.len(),
        predictions: predictions.as_ref(),
        sad: sad.as_ref(),
    };
    match search {
        ParitySearch::Refine => run_seeded_refine(client, ctx, width, height, &targets, REFINE_RADIUS),
        _ => run_block_search(client, ctx, width, height, &targets),
    }

    let field = read_cubecl(client, mv_field);
    let field_bits = field.iter().map(|value| value.to_bits()).collect();
    let sad = match sad {
        Some(handle) => read_cubecl(client, handle),
        None => Vec::new(),
    };

    (field_bits, sad)
}

/// The field and SAD output the rust-gpu search leaves.
fn rust_gpu_search(
    client: &GpuClient,
    search: ParitySearch,
    ctx: &MotionCtx,
    size: (u32, u32),
    inputs: &ParityInputs,
) -> (Vec<u32>, Vec<f32>) {
    let (width, height) = size;
    let pyramid = client.upload_read_only(&inputs.pyramid);
    let pyramid = pyramid.expect("the pyramid uploads");
    let neighbour_slots = client.upload_read_only(&NEIGHBOUR_SLOTS);
    let neighbour_slots = neighbour_slots.expect("the slot table uploads");
    let mv_field = client.upload(&inputs.field);
    let mv_field = mv_field.expect("the field uploads");
    let predictions = inputs.predictions.as_ref().map(|words| {
        let buffer = client.upload_read_only(words);
        buffer.expect("the predictions upload")
    });
    let sad = inputs.sad.as_ref().map(|values| {
        let buffer = client.upload(values);
        buffer.expect("the SAD output uploads")
    });

    let targets = GpuMatchTargets {
        pyramid: &pyramid,
        frame_count: FRAME_COUNT,
        centre_slot: CENTRE_SLOT,
        neighbour_slots: &neighbour_slots,
        neighbours: NEIGHBOURS as u32,
        mv_field: &mv_field,
        mv_len: inputs.field.len(),
        predictions: predictions.as_ref(),
        sad: sad.as_ref(),
    };
    let queued = match search {
        ParitySearch::Refine => gpu_seeded_refine(client, ctx, width, height, &targets, REFINE_RADIUS),
        _ => gpu_block_search(client, ctx, width, height, &targets),
    };
    queued.expect("the rust-gpu search queues");

    let field = client.read(&mv_field);
    let field = field.expect("the field reads back");
    let sad = match sad {
        Some(buffer) => {
            let values = client.read(&buffer);
            values.expect("the SAD output reads back")
        },
        None => Vec::new(),
    };

    (field, sad)
}

/// Compares motion vectors exactly where kernels are bit-exact, and allows 1% of them to differ
/// elsewhere.
fn assert_vectors_parity(api: GpuApi, label: &str, expected: &[u32], got: &[u32]) {
    if is_bit_exact(api) {
        assert_bits_eq(label, expected, got);
        return;
    }

    assert_eq!(expected.len(), got.len(), "{label}: the lengths differ");
    let differing = expected
        .iter()
        .zip(got)
        .filter(|(expected, got)| expected != got)
        .count();
    assert!(
        differing * 100 <= expected.len(),
        "{label}: {differing} of {} vectors differ",
        expected.len()
    );
}

#[test]
fn block_match_matches_cubecl_production() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let align = shared_align(&cubecl, &gpu);
    let api = gpu.api();

    for (width, height) in MOTION_PARITY_SIZES {
        for search in PARITY_SEARCHES {
            let ctx = search.ctx(width, height, align);
            let inputs = parity_inputs(search, &ctx, width, height);
            let size = (width, height);

            let (expected_field, expected_sad) = cubecl_search(&cubecl, search, &ctx, size, &inputs);
            let (field, sad) = rust_gpu_search(&gpu, search, &ctx, size, &inputs);

            let label = format!("{search:?} {width}x{height}");
            let field_label = format!("{label} field");
            assert_vectors_parity(api, &field_label, &expected_field, &field);

            assert_eq!(sad.len(), expected_sad.len(), "{label}: the SAD lengths differ");
            let means_start = expected_sad.len() / 2;
            let (expected_wins, expected_means) = expected_sad.split_at(means_start);
            let (wins, means) = sad.split_at(means_start);
            let wins_label = format!("{label} winning SADs");
            let means_label = format!("{label} window means");
            assert_sum_parity(api, &wins_label, expected_wins, wins);
            assert_sum_parity(api, &means_label, expected_means, means);
        }
    }
}

/// Runs the coarse pass of `ctx` alone on `runner`, from a zeroed field.
fn coarse_only(
    runner: &dyn MatchRunner,
    search: ParitySearch,
    ctx: &MotionCtx,
    size: (u32, u32),
) -> Vec<i32> {
    let (width, height) = size;
    let level = coarse_level(ctx, width, height, FRAME_COUNT);
    let level = level.expect("the search has a coarse level");
    let pyramid = parity_pyramid(ctx, width, height);
    let field = vec![0i32; NEIGHBOURS * ctx.mv_stride() as usize];
    let predictions = search.reads_predictions().then(|| PREDICTIONS.concat());

    let job = CoarseJob {
        shape: CoarseShape {
            level_width: level.width,
            level_height: level.height,
            blksize: level.blksize,
            step: level.step,
            search_radius: ctx.coarse_search_radius,
            scale: level.scale,
            fine_blocks_x: ctx.blocks_x,
            fine_blocks_y: ctx.blocks_y,
            fine_step: ctx.step,
        },
        frames: &pyramid,
        level_offset: level.level_offset,
        slot_pixels: level.slot_pixels,
        centre_slot: CENTRE_SLOT,
        neighbour_slots: &NEIGHBOUR_SLOTS,
        mv_stride: ctx.mv_stride(),
        field: &field,
        predictions: predictions.as_deref(),
    };

    runner.coarse(&job)
}

#[test]
fn coarse_pass_matches_cubecl_production() {
    let cubecl = CubeclRunner::new();
    let gpu = GpuRunner::new();
    let cubecl_client = cubecl_client();
    let gpu_client = gpu.client();
    let shared = shared_align(&cubecl_client, gpu_client);
    let api = gpu_client.api();

    for (width, height) in MOTION_PARITY_SIZES {
        for search in [ParitySearch::Deep, ParitySearch::Refit] {
            let ctx = search.ctx(width, height, shared);
            let size = (width, height);

            let expected = coarse_only(&cubecl, search, &ctx, size);
            let got = coarse_only(&gpu, search, &ctx, size);

            let expected_bits: Vec<u32> = expected.iter().map(|value| *value as u32).collect();
            let got_bits: Vec<u32> = got.iter().map(|value| *value as u32).collect();
            let label = format!("{search:?} coarse {width}x{height}");
            assert_vectors_parity(api, &label, &expected_bits, &got_bits);
        }
    }
}

#[test]
fn parity_covers_every_block_match_entry() {
    let align = StorageAlign::new(32);
    let mut covered = Vec::new();

    for search in PARITY_SEARCHES {
        let ctx = search.ctx(1920, 1080, align);
        let model_candidate = search.reads_predictions();

        if let Some(level) = coarse_level(&ctx, 1920, 1080, FRAME_COUNT) {
            let coarse = coarse_variant(&level, ctx.coarse_search_radius, model_candidate);
            let coarse = coarse.expect("every parity coarse search has an entry");
            covered.push(coarse.kernel.name);
        }

        let fine = fine_variant(
            ctx.blksize,
            ctx.search_radius,
            search.writes_sad(),
            model_candidate,
        );
        let fine = fine.expect("every parity fine search has an entry");
        covered.push(fine.kernel.name);
    }

    let mut every = vec![
        MC_BLOCK_MATCH_COARSE_DEEP.name,
        MC_BLOCK_MATCH_COARSE_REFIT.name,
        MC_BLOCK_MATCH_FINE_REFINE.name,
        MC_BLOCK_MATCH_FINE_SAD.name,
        MC_BLOCK_MATCH_FINE_SAD_MODEL.name,
    ];
    covered.sort_unstable();
    covered.dedup();
    every.sort_unstable();
    assert_eq!(covered, every);
}
