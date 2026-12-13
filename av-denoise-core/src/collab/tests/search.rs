use bytemuck::Pod;
use half::f16;

use crate::bench_api::grain_autocov::decaying_grain_table;
use crate::collab::aggregate::{CollabAccumulators, CollabFrame};
use crate::collab::constants::{
    Centre,
    CollabVariant,
    GROUP_SIZE_MASK,
    GROUP_USES_GRID,
    MEMBER_WORDS,
    Walk,
    cross_frame_accum_scale,
    dct_noise_profile,
    kaiser_window,
    unpack_pos_host,
    unpack_t_host,
    weight_scale,
};
use crate::collab::filter::CollabFilterLaunch;
use crate::collab::geometry::{ref_count, ref_pos, refs_along};
use crate::collab::search::CollabSearchLaunch;
use crate::collab::{CollabClientExt, MAX_K, STEP, grid_frames};
use crate::gpu::parity::assert_bits_eq;
use crate::gpu::{GpuBuffer, GpuClient, WORD_BYTES};
use crate::noise::{DerivedValues, GRAIN_AUTOCOV_WORDS, NOISE_CHANNELS};
use crate::testing::test_gpu_client;
use crate::tune::diff_plane;
use crate::tune::sites::{SEARCH_TIE_MARGIN, SearchVariant, SearchVerifyContext, verify_search_members};

/// Motion block step used in search fixtures.
pub(super) const BLK_STEP: u32 = 8;

/// Motion block size used in search fixtures.
pub(super) const BLKSIZE: u32 = 16;

/// Grain level large enough to reorder centre candidates on synthetic fixtures.
pub(super) const TEST_GRAIN_LEVEL: f32 = 0.08;

/// Synthetic inputs for a single `collab_search` dispatch.
pub(super) struct SearchCase {
    /// Interleaved ring samples, `(2 * radius + 1)` frames.
    pub(super) ring: Vec<f32>,
    /// Motion vectors, `2 * radius * mv_stride` words.
    pub(super) mv_field: Vec<i32>,
    /// Block confidences, `2 * radius * conf_stride` words.
    pub(super) confidence: Vec<f32>,
    /// Ring slot index of each temporal neighbour.
    pub(super) neighbour_slots: Vec<u32>,
    /// Optional grain autocovariance table (luma only).
    pub(super) grain_autocov: Option<Vec<f32>>,
    /// Ring slot holding the centre frame.
    pub(super) centre_slot: u32,
    /// Minimum motion-block confidence for temporal members.
    pub(super) c_min: f32,
    /// Temporal radius in frames.
    pub(super) radius: u32,
    /// Frames per temporal volume.
    pub(super) grid_frames: u32,
    /// Words between neighbours in `mv_field`.
    pub(super) mv_stride: u32,
    /// Words between neighbours in `confidence`.
    pub(super) conf_stride: u32,
    /// Motion block step in pixels.
    pub(super) blk_step: u32,
    /// Motion block size in pixels.
    pub(super) blksize: u32,
    /// Motion blocks across the frame.
    pub(super) blocks_x: u32,
    /// Motion blocks down the frame.
    pub(super) blocks_y: u32,
    /// Frame width in pixels.
    pub(super) width: u32,
    /// Frame height in pixels.
    pub(super) height: u32,
    /// Channels per pixel.
    pub(super) channels: u32,
    /// Centre search half-width in pixels.
    pub(super) spatial_radius: u32,
}

impl SearchCase {
    /// Deterministic hash-based value in `0..1`.
    fn hash_unit(seed: u32) -> f32 {
        let mut x = seed.wrapping_mul(0x9E37_79B9);
        x ^= x >> 16;
        x = x.wrapping_mul(0x85EB_CA6B);
        x ^= x >> 13;
        x = x.wrapping_mul(0xC2B2_AE35);
        x ^= x >> 16;

        (x & 0x00FF_FFFF) as f32 / 16_777_216.0
    }

    /// Builds a synthetic noisy cross-frame case with varied motion and confidence.
    pub(super) fn synthetic(
        width: u32,
        height: u32,
        channels: u32,
        radius: u32,
        spatial_radius: u32,
        grain_matching: bool,
    ) -> Self {
        let frames = 2 * radius + 1;
        let pixels = (width * height) as usize;
        let mut ring = Vec::with_capacity(frames as usize * pixels * channels as usize);

        for slot in 0..frames {
            for y in 0..height {
                for x in 0..width {
                    for ch in 0..channels {
                        let base_x = (x + slot) % width;
                        let base_y = (y + slot / 2) % height;
                        let grad =
                            (base_x as f32 / width as f32) * 0.4 + (base_y as f32 / height as f32) * 0.3;
                        let seed = ((slot * 131 + y) * 1009 + x) * 17 + ch * 7;
                        let noise = (Self::hash_unit(seed) - 0.5) * 0.25;
                        ring.push(grad + noise);
                    }
                }
            }
        }

        let blocks_x = width.div_ceil(BLK_STEP);
        let blocks_y = height.div_ceil(BLK_STEP);
        let blocks = blocks_x * blocks_y;
        let conf_stride = blocks;
        let mv_stride = blocks * 2;
        let neighbours = 2 * radius;

        let mut mv_field = vec![0_i32; (neighbours * mv_stride) as usize];
        let mut confidence = vec![0.0_f32; (neighbours * conf_stride) as usize];
        for t in 0..neighbours {
            for block in 0..blocks {
                let mv_idx = (t * mv_stride + block * 2) as usize;
                let dx = ((block + t) % 5) as i32 - 2;
                let dy = ((block * 3 + t) % 5) as i32 - 2;
                mv_field[mv_idx] = dx;
                mv_field[mv_idx + 1] = dy;

                let conf_idx = (t * conf_stride + block) as usize;
                let conf = if (block + t) % 7 == 0 { 0.01 } else { 0.85 };
                confidence[conf_idx] = conf;
            }
        }

        let centre_slot = radius;
        let mut neighbour_slots = Vec::with_capacity(neighbours as usize);
        for slot in 0..frames {
            if slot != centre_slot {
                neighbour_slots.push(slot);
            }
        }

        let grain_autocov = if grain_matching && channels == 1 {
            let table = decaying_grain_table(TEST_GRAIN_LEVEL);
            Some(table)
        } else {
            None
        };

        Self {
            ring,
            mv_field,
            confidence,
            neighbour_slots,
            grain_autocov,
            centre_slot,
            c_min: 0.2,
            radius,
            grid_frames: grid_frames(radius),
            mv_stride,
            conf_stride,
            blk_step: BLK_STEP,
            blksize: BLKSIZE,
            blocks_x,
            blocks_y,
            width,
            height,
            channels,
            spatial_radius,
        }
    }
}

fn upload_ro<T: Pod>(client: &GpuClient, values: &[T]) -> GpuBuffer {
    client.upload_read_only(values).expect("upload buffer")
}

/// Runs `collab_search` on rust-gpu and reads back the member words.
pub(super) fn run_search_rust_gpu(client: &GpuClient, case: &SearchCase, variant: SearchVariant) -> Vec<u32> {
    let ring = upload_ro(client, &case.ring);
    let mv_field = upload_ro(client, &case.mv_field);
    let confidence = upload_ro(client, &case.confidence);
    let neighbour_slots = upload_ro(client, &case.neighbour_slots);
    let grain_buf = case.grain_autocov.as_ref().map(|table| upload_ro(client, table));

    let refs = ref_count(case.width, case.height);
    let words = refs * MEMBER_WORDS as usize;
    let members_bytes = words as u64 * WORD_BYTES;
    let members = client.alloc(members_bytes).expect("alloc members");

    let launch = CollabSearchLaunch {
        ring: &ring,
        search_ring: None,
        mv_field: &mv_field,
        confidence: &confidence,
        neighbour_slots: &neighbour_slots,
        grain_autocov: grain_buf.as_ref(),
        members: &members,
        centre_slot: case.centre_slot,
        c_min: case.c_min,
        radius: case.radius,
        grid_frames: case.grid_frames,
        mv_stride: case.mv_stride,
        conf_stride: case.conf_stride,
        blk_step: case.blk_step,
        blksize: case.blksize,
        blocks_x: case.blocks_x,
        blocks_y: case.blocks_y,
        width: case.width,
        height: case.height,
        channels: case.channels,
        spatial_radius: case.spatial_radius,
    };

    client
        .run_collab_search(&launch, variant)
        .expect("run_collab_search failed");

    client.read(&members).expect("read members")
}

#[test]
fn grain_matching_drops_adjacent_grain_match_on_rust_gpu() {
    let gpu = test_gpu_client();
    let side = 32_u32;
    let column_steps = [1.0_f32, 1.0, 1.0, -1.0, -2.0];
    let step_size = 0.01_f32;

    let mut column_offsets = Vec::with_capacity(side as usize);
    let mut offset = 0.0_f32;
    for x in 0..side as usize {
        column_offsets.push(offset);
        offset += column_steps[x % column_steps.len()] * step_size;
    }

    let mut frame = Vec::with_capacity((side * side) as usize);
    for y in 0..side {
        let row_level = SearchCase::hash_unit(y * 11 + 3);
        for &col in &column_offsets {
            frame.push(row_level + col);
        }
    }

    let mut case = SearchCase::synthetic(side, side, 1, 1, 4, false);
    case.ring = frame.repeat(3);
    case.c_min = 2.0;

    let baseline = SearchVariant(CollabVariant::BASELINE);
    let plain_words = run_search_rust_gpu(&gpu, &case, baseline);
    let plain_second = unpack_pos_host(plain_words[1]);
    assert_eq!(plain_second, (1, 0), "without grain table the 1 px copy wins");

    let mut table = vec![0.0_f32; GRAIN_AUTOCOV_WORDS as usize];
    table[0] = 1.0e-4;
    table[1] = 6.0e-5;
    case.grain_autocov = Some(table);

    let grain_words = run_search_rust_gpu(&gpu, &case, baseline);
    let grain_second = unpack_pos_host(grain_words[1]);
    assert_eq!(grain_second, (4, 0), "with grain table the 4 px copy wins");
}

#[test]
fn grain_matching_changes_the_split_search_groups_on_rust_gpu() {
    let gpu = test_gpu_client();
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let plain = SearchCase::synthetic(64, 48, 1, 2, 9, false);
    let grain = SearchCase::synthetic(64, 48, 1, 2, 9, true);

    let plain_words = run_search_rust_gpu(&gpu, &plain, baseline);
    let grain_words = run_search_rust_gpu(&gpu, &grain, baseline);
    assert_ne!(plain_words, grain_words);
}

#[test]
fn reference_patch_is_always_the_first_member_on_rust_gpu() {
    let gpu = test_gpu_client();
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let case = SearchCase::synthetic(64, 48, 1, 2, 9, false);
    let words = run_search_rust_gpu(&gpu, &case, baseline);
    let refs_x = refs_along(case.width);

    for (ref_idx, group) in words.chunks(MEMBER_WORDS as usize).enumerate() {
        let index = ref_idx as u32;
        let rx = ref_pos(index % refs_x, case.width);
        let ry = ref_pos(index / refs_x, case.height);
        let first_pos = unpack_pos_host(group[0]);
        let first_t = unpack_t_host(group[0]);
        assert_eq!((first_pos, first_t), ((rx, ry), 0));
    }
}

#[test]
fn every_reference_gets_a_group_past_the_dead_groups_on_rust_gpu() {
    let gpu = test_gpu_client();
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let case = SearchCase::synthetic(104, 32, 1, 1, 9, false);
    let words = run_search_rust_gpu(&gpu, &case, baseline);
    let refs = ref_count(case.width, case.height);

    let groups: Vec<&[u32]> = words.chunks(MEMBER_WORDS as usize).collect();
    assert_eq!(groups.len(), refs);

    for group in groups {
        let k_use = group[MAX_K as usize] & GROUP_SIZE_MASK;
        assert!(k_use > 0, "every live reference must have at least one member");
    }
}

#[test]
fn temporal_members_follow_mv_prediction_and_confidence_gate_on_rust_gpu() {
    let gpu = test_gpu_client();
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let (width, height) = (96_u32, 96_u32);
    let radius = 2_u32;
    let ref_xy = (64_u32, 64_u32);

    let mut case = SearchCase::synthetic(width, height, 1, radius, 4, false);
    case.confidence.fill(1.0);
    for t in 0..(2 * radius) {
        for block in 0..case.conf_stride {
            let mv_idx = (t * case.mv_stride + block * 2) as usize;
            case.mv_field[mv_idx] = 3;
            case.mv_field[mv_idx + 1] = -2;
        }
    }

    let words = run_search_rust_gpu(&gpu, &case, baseline);
    let refs_x = refs_along(width);
    let ref_idx = ((ref_xy.1 / STEP) * refs_x + (ref_xy.0 / STEP)) as usize;
    let group = &words[ref_idx * MEMBER_WORDS as usize..(ref_idx + 1) * MEMBER_WORDS as usize];
    let group_word = group[MAX_K as usize];
    assert_ne!(
        group_word & GROUP_USES_GRID,
        0,
        "confident neighbours build a grid"
    );

    let expected_pos = (ref_xy.0 + 3, ref_xy.1 - 2);
    for &member in &group[1..4] {
        let pos = unpack_pos_host(member);
        let packed_t = unpack_t_host(member);
        assert_eq!(pos, expected_pos, "temporal member follows motion vector");
        assert!(packed_t >= 1, "temporal member comes from a neighbour frame");
    }

    // Gate neighbour 0 (t = 0, packed_t = 1) below c_min.
    for block in 0..case.conf_stride {
        case.confidence[block as usize] = 0.0;
    }
    let gated_words = run_search_rust_gpu(&gpu, &case, baseline);
    let gated_group = &gated_words[ref_idx * MEMBER_WORDS as usize..(ref_idx + 1) * MEMBER_WORDS as usize];
    for &member in &gated_group[..MAX_K as usize] {
        let packed_t = unpack_t_host(member);
        assert_ne!(packed_t, 1, "gated neighbour must contribute no member");
    }

    // Gate every neighbour so the group falls back to centre-only members.
    case.c_min = 2.0;
    let fallback_words = run_search_rust_gpu(&gpu, &case, baseline);
    let fallback_group =
        &fallback_words[ref_idx * MEMBER_WORDS as usize..(ref_idx + 1) * MEMBER_WORDS as usize];
    let fallback_word = fallback_group[MAX_K as usize];
    assert_eq!(
        fallback_word & GROUP_USES_GRID,
        0,
        "all gated falls back to centre"
    );
    for &member in &fallback_group[..MAX_K as usize] {
        assert_eq!(
            unpack_t_host(member),
            0,
            "fallback members are all in centre frame"
        );
    }
}

/// Runs `collab_search` with optional f16 search ring and reads back the member words.
fn run_search_mode(
    client: &GpuClient,
    case: &SearchCase,
    variant: SearchVariant,
    f16_search: bool,
) -> Vec<u32> {
    let ring = upload_ro(client, &case.ring);
    let search_ring = if f16_search {
        let half_ring: Vec<f16> = case.ring.iter().copied().map(f16::from_f32).collect();
        let buffer = upload_ro(client, &half_ring);
        Some(buffer)
    } else {
        None
    };
    let mv_field = upload_ro(client, &case.mv_field);
    let confidence = upload_ro(client, &case.confidence);
    let neighbour_slots = upload_ro(client, &case.neighbour_slots);
    let grain_buf = case.grain_autocov.as_ref().map(|table| upload_ro(client, table));

    let refs = ref_count(case.width, case.height);
    let words = refs * MEMBER_WORDS as usize;
    let members_bytes = words as u64 * WORD_BYTES;
    let members = client.alloc(members_bytes).expect("alloc members");

    let launch = CollabSearchLaunch {
        ring: &ring,
        search_ring: search_ring.as_ref(),
        mv_field: &mv_field,
        confidence: &confidence,
        neighbour_slots: &neighbour_slots,
        grain_autocov: grain_buf.as_ref(),
        members: &members,
        centre_slot: case.centre_slot,
        c_min: case.c_min,
        radius: case.radius,
        grid_frames: case.grid_frames,
        mv_stride: case.mv_stride,
        conf_stride: case.conf_stride,
        blk_step: case.blk_step,
        blksize: case.blksize,
        blocks_x: case.blocks_x,
        blocks_y: case.blocks_y,
        width: case.width,
        height: case.height,
        channels: case.channels,
        spatial_radius: case.spatial_radius,
    };

    client
        .run_collab_search(&launch, variant)
        .expect("run_collab_search failed");

    client.read(&members).expect("read members")
}

fn assert_strip_shared_matches_baseline(gpu: &GpuClient, label: &str, case: &SearchCase, f16_search: bool) {
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let clipped_strip = SearchVariant(CollabVariant {
        centre: Centre::StripShared,
        ..CollabVariant::BASELINE
    });
    let uniform_strip = SearchVariant(CollabVariant {
        walk: Walk::Uniform,
        centre: Centre::StripShared,
        ..CollabVariant::BASELINE
    });

    let expected = run_search_mode(gpu, case, baseline, f16_search);
    for (walk_label, variant) in [("clipped", clipped_strip), ("uniform", uniform_strip)] {
        let got = run_search_mode(gpu, case, variant, f16_search);
        let case_label = format!("{label} strip_shared {walk_label} f16={f16_search}");
        assert_bits_eq(&case_label, &expected, &got);
    }
}

#[test]
fn strip_shared_matches_baseline_across_channels_radii_and_precision() {
    let gpu = test_gpu_client();
    let supports_f16 = gpu.properties().supports_f16;
    let modes: &[bool] = if supports_f16 { &[false, true] } else { &[false] };

    for &f16_search in modes {
        for channels in [1_u32, 2] {
            for spatial_radius in [9_u32, 16] {
                let case = SearchCase::synthetic(128, 48, channels, 2, spatial_radius, false);
                let label = format!("c{channels}_r{spatial_radius}");
                assert_strip_shared_matches_baseline(&gpu, &label, &case, f16_search);

                if channels == 1 {
                    let grain_case = SearchCase::synthetic(128, 48, 1, 2, spatial_radius, true);
                    let grain_label = format!("c1_r{spatial_radius}_grain");
                    assert_strip_shared_matches_baseline(&gpu, &grain_label, &grain_case, f16_search);
                }
            }
        }
    }
}

#[test]
fn strip_shared_matches_baseline_on_non_multiple_of_four_widths() {
    let gpu = test_gpu_client();
    let supports_f16 = gpu.properties().supports_f16;

    for (width, height) in [(37_u32, 25_u32), (65, 33), (101, 41), (1922, 24)] {
        let case = SearchCase::synthetic(width, height, 1, 1, 9, false);
        let label = format!("odd_{width}x{height}_c1");
        assert_strip_shared_matches_baseline(&gpu, &label, &case, false);

        if supports_f16 {
            assert_strip_shared_matches_baseline(&gpu, &label, &case, true);
        }
    }
}

#[test]
fn strip_shared_matches_baseline_on_flat_and_letterbox_tie_breakers() {
    let gpu = test_gpu_client();
    let (width, height) = (128_u32, 48_u32);

    let mut flat = SearchCase::synthetic(width, height, 1, 1, 9, false);
    flat.ring.fill(0.5);
    flat.c_min = 2.0;
    assert_strip_shared_matches_baseline(&gpu, "flat_c1", &flat, false);

    let mut letterbox = SearchCase::synthetic(width, height, 1, 1, 9, false);
    let frames = 2 * letterbox.radius + 1;
    let pixels = (width * height) as usize;
    for slot in 0..frames as usize {
        for y in 0..height as usize {
            if y < 12 || y >= (height as usize - 12) {
                let row_start = slot * pixels + y * width as usize;
                let row_end = row_start + width as usize;
                letterbox.ring[row_start..row_end].fill(0.0);
            }
        }
    }
    letterbox.c_min = 2.0;
    assert_strip_shared_matches_baseline(&gpu, "letterbox_c1", &letterbox, false);

    if gpu.properties().supports_f16 {
        assert_strip_shared_matches_baseline(&gpu, "flat_c1", &flat, true);
        assert_strip_shared_matches_baseline(&gpu, "letterbox_c1", &letterbox, true);
    }
}

fn assert_sliding_box_passes_tie_bound(gpu: &GpuClient, label: &str, case: &SearchCase, f16_search: bool) {
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let sliding_box = SearchVariant(CollabVariant {
        centre: Centre::SlidingBox,
        ..CollabVariant::BASELINE
    });

    let expected = run_search_mode(gpu, case, baseline, f16_search);
    let got = run_search_mode(gpu, case, sliding_box, f16_search);

    let context = SearchVerifyContext {
        ring: &case.ring,
        neighbour_slots: &case.neighbour_slots,
        grain_autocov: case.grain_autocov.as_deref(),
        centre_slot: case.centre_slot,
        width: case.width,
        height: case.height,
        channels: case.channels,
        radius: case.radius,
        grid_frames: case.grid_frames,
        f16_search,
        tie_margin: SEARCH_TIE_MARGIN,
    };
    let verdict = verify_search_members(&expected, &got, &context);
    assert!(
        verdict.passed(),
        "{label} sliding_box f16={f16_search}: {verdict:?}"
    );
}

#[test]
fn sliding_box_passes_tie_bound_across_channels_radii_precision_and_volumes() {
    let gpu = test_gpu_client();
    let supports_f16 = gpu.properties().supports_f16;
    let modes: &[bool] = if supports_f16 { &[false, true] } else { &[false] };

    for &f16_search in modes {
        for channels in [1_u32, 2] {
            for spatial_radius in [9_u32, 16] {
                for radius in [1_u32, 2] {
                    let case = SearchCase::synthetic(128, 96, channels, radius, spatial_radius, false);
                    let label = format!("c{channels}_r{spatial_radius}_t{radius}_grid");
                    assert_sliding_box_passes_tie_bound(&gpu, &label, &case, f16_search);

                    let mut centre_only =
                        SearchCase::synthetic(128, 96, channels, radius, spatial_radius, false);
                    centre_only.c_min = 2.0;
                    let centre_label = format!("c{channels}_r{spatial_radius}_t{radius}_centre");
                    assert_sliding_box_passes_tie_bound(&gpu, &centre_label, &centre_only, f16_search);

                    if channels == 1 {
                        let grain_case = SearchCase::synthetic(128, 96, 1, radius, spatial_radius, true);
                        let grain_label = format!("c1_r{spatial_radius}_t{radius}_grain");
                        assert_sliding_box_passes_tie_bound(&gpu, &grain_label, &grain_case, f16_search);
                    }
                }
            }
        }
    }
}

#[test]
fn sliding_box_passes_tie_bound_on_odd_dimensions_and_flat_letterbox() {
    let gpu = test_gpu_client();
    let supports_f16 = gpu.properties().supports_f16;

    for (width, height) in [(37_u32, 29_u32), (65, 49), (101, 41)] {
        let case = SearchCase::synthetic(width, height, 1, 1, 9, false);
        let label = format!("odd_{width}x{height}_c1");
        assert_sliding_box_passes_tie_bound(&gpu, &label, &case, false);

        if supports_f16 {
            assert_sliding_box_passes_tie_bound(&gpu, &label, &case, true);
        }
    }

    let (width, height) = (128_u32, 96_u32);
    let mut flat = SearchCase::synthetic(width, height, 1, 1, 9, false);
    flat.ring.fill(0.5);
    flat.c_min = 2.0;
    assert_sliding_box_passes_tie_bound(&gpu, "flat_c1", &flat, false);

    let mut letterbox = SearchCase::synthetic(width, height, 1, 1, 9, false);
    let frames = 2 * letterbox.radius + 1;
    let pixels = (width * height) as usize;
    for slot in 0..frames as usize {
        for y in 0..height as usize {
            if y < 12 || y >= (height as usize - 12) {
                let row_start = slot * pixels + y * width as usize;
                let row_end = row_start + width as usize;
                letterbox.ring[row_start..row_end].fill(0.0);
            }
        }
    }
    letterbox.c_min = 2.0;
    assert_sliding_box_passes_tie_bound(&gpu, "letterbox_c1", &letterbox, false);

    if supports_f16 {
        assert_sliding_box_passes_tie_bound(&gpu, "flat_c1", &flat, true);
        assert_sliding_box_passes_tie_bound(&gpu, "letterbox_c1", &letterbox, true);
    }
}

fn run_split_collab_output(
    gpu: &GpuClient,
    case: &SearchCase,
    variant: SearchVariant,
    f16_search: bool,
) -> Vec<f32> {
    let ring = upload_ro(gpu, &case.ring);
    let search_ring = if f16_search {
        let half_ring: Vec<f16> = case.ring.iter().map(|&value| f16::from_f32(value)).collect();
        let buffer = upload_ro(gpu, &half_ring);
        Some(buffer)
    } else {
        None
    };
    let mv_field = upload_ro(gpu, &case.mv_field);
    let confidence = upload_ro(gpu, &case.confidence);
    let neighbour_slots = upload_ro(gpu, &case.neighbour_slots);
    let grain_buf = case.grain_autocov.as_ref().map(|table| upload_ro(gpu, table));

    let refs = ref_count(case.width, case.height);
    let members = gpu
        .alloc((refs * MEMBER_WORDS as usize) as u64 * WORD_BYTES)
        .expect("alloc members");

    let search = CollabSearchLaunch {
        ring: &ring,
        search_ring: search_ring.as_ref(),
        mv_field: &mv_field,
        confidence: &confidence,
        neighbour_slots: &neighbour_slots,
        grain_autocov: grain_buf.as_ref(),
        members: &members,
        centre_slot: case.centre_slot,
        c_min: case.c_min,
        radius: case.radius,
        grid_frames: case.grid_frames,
        mv_stride: case.mv_stride,
        conf_stride: case.conf_stride,
        blk_step: case.blk_step,
        blksize: case.blksize,
        blocks_x: case.blocks_x,
        blocks_y: case.blocks_y,
        width: case.width,
        height: case.height,
        channels: case.channels,
        spatial_radius: case.spatial_radius,
    };
    gpu.run_collab_search(&search, variant)
        .expect("run_collab_search failed");

    let profile = dct_noise_profile(0.0);
    let mut sigma = [0.0_f32; NOISE_CHANNELS as usize];
    sigma[..case.channels as usize].fill(0.02);
    let derived = DerivedValues {
        sigma,
        weight_scale: weight_scale(0.02, &profile),
        ..DerivedValues::default()
    };
    let noise = upload_ro(gpu, &derived.to_words());
    let dct_profile = upload_ro(gpu, &profile);
    let kaiser = upload_ro(gpu, &kaiser_window(2.0));

    let frames = 2 * case.radius + 1;
    let pixels = case.width * case.height;
    let accum = gpu
        .alloc(u64::from(pixels * case.channels * frames) * WORD_BYTES)
        .expect("alloc accum");
    let wsum = gpu
        .alloc(u64::from(pixels * frames) * WORD_BYTES)
        .expect("alloc wsum");
    let group_weight = gpu.alloc(refs as u64 * WORD_BYTES).expect("alloc group_weight");
    let output = gpu
        .alloc(u64::from(pixels * case.channels) * WORD_BYTES)
        .expect("alloc output");

    let accumulators = CollabAccumulators {
        accum: &accum,
        wsum: &wsum,
    };
    for slot in 0..frames {
        gpu.run_collab_zero_accum(&accumulators, slot * pixels, pixels, case.channels)
            .expect("zero accum");
    }

    let accum_scale = cross_frame_accum_scale(case.spatial_radius, case.radius);
    let filter = CollabFilterLaunch {
        ring: &ring,
        members: &members,
        neighbour_slots: &neighbour_slots,
        noise: &noise,
        colour_gains: None,
        colour_means: None,
        noise_map: None,
        dct_profile: &dct_profile,
        kaiser: &kaiser,
        accum: &accum,
        wsum: &wsum,
        group_weight: &group_weight,
        centre_slot: case.centre_slot,
        lambda_ht: 4.158,
        accum_scale,
        pool_ratio: 0.0,
        colour_scale: 0.0,
        colour_on: false,
        grid_frames: case.grid_frames,
        width: case.width,
        height: case.height,
        channels: case.channels,
        pooled: false,
    };
    gpu.run_collab_filter(&filter, 8)
        .expect("run_collab_filter failed");

    let frame = CollabFrame {
        width: case.width,
        height: case.height,
        channels: case.channels,
    };
    gpu.run_collab_normalise(&accumulators, &kaiser, &output, case.centre_slot * pixels, frame)
        .expect("run_collab_normalise failed");

    gpu.read(&output).expect("read normalised output")
}

#[test]
fn sliding_box_end_to_end_collab_psnr_exceeds_80_db() {
    let gpu = test_gpu_client();
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let sliding_box = SearchVariant(CollabVariant {
        centre: Centre::SlidingBox,
        ..CollabVariant::BASELINE
    });

    for channels in [1_u32, 2] {
        let case = SearchCase::synthetic(128, 96, channels, 2, 9, channels == 1);
        let want_f32 = run_split_collab_output(&gpu, &case, baseline, false);
        let got_f32 = run_split_collab_output(&gpu, &case, sliding_box, false);
        let diff_f32 = diff_plane(&want_f32, &got_f32);

        assert!(
            diff_f32.psnr >= 80.0 && diff_f32.max_abs < 1e-3,
            "c={channels} f32: psnr={:.2} dB max_abs={:.3e}",
            diff_f32.psnr,
            diff_f32.max_abs
        );

        if gpu.properties().supports_f16 {
            let base_f16 = run_split_collab_output(&gpu, &case, baseline, true);
            let box_f16 = run_split_collab_output(&gpu, &case, sliding_box, true);
            let base_vs_f32 = diff_plane(&want_f32, &base_f16);
            let box_vs_f32 = diff_plane(&want_f32, &box_f16);

            assert!(
                box_vs_f32.psnr + 1.0 >= base_vs_f32.psnr,
                "c={channels} f16 vs f32: sliding_box {:.2} dB < global {:.2} dB",
                box_vs_f32.psnr,
                base_vs_f32.psnr
            );
        }
    }
}

fn assert_sliding_box_tiled_passes_tie_bound(
    gpu: &GpuClient,
    label: &str,
    case: &SearchCase,
    f16_search: bool,
) {
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let sliding_box_tiled = SearchVariant(CollabVariant {
        centre: Centre::SlidingBoxTiled,
        ..CollabVariant::BASELINE
    });

    let expected = run_search_mode(gpu, case, baseline, f16_search);
    let got = run_search_mode(gpu, case, sliding_box_tiled, f16_search);

    let context = SearchVerifyContext {
        ring: &case.ring,
        neighbour_slots: &case.neighbour_slots,
        grain_autocov: case.grain_autocov.as_deref(),
        centre_slot: case.centre_slot,
        width: case.width,
        height: case.height,
        channels: case.channels,
        radius: case.radius,
        grid_frames: case.grid_frames,
        f16_search,
        tie_margin: SEARCH_TIE_MARGIN,
    };
    let verdict = verify_search_members(&expected, &got, &context);
    assert!(
        verdict.passed(),
        "{label} sliding_box_tiled f16={f16_search}: {verdict:?}"
    );
}

#[test]
fn sliding_box_tiled_passes_tie_bound_across_channels_radii_precision_and_volumes() {
    let gpu = test_gpu_client();
    let supports_f16 = gpu.properties().supports_f16;
    let modes: &[bool] = if supports_f16 { &[false, true] } else { &[false] };

    for &f16_search in modes {
        for channels in [1_u32, 2] {
            for spatial_radius in [4_u32, 9] {
                for radius in [1_u32, 2] {
                    let case = SearchCase::synthetic(128, 96, channels, radius, spatial_radius, false);
                    let label = format!("c{channels}_r{spatial_radius}_t{radius}_grid");
                    assert_sliding_box_tiled_passes_tie_bound(&gpu, &label, &case, f16_search);

                    let mut centre_only =
                        SearchCase::synthetic(128, 96, channels, radius, spatial_radius, false);
                    centre_only.c_min = 2.0;
                    let centre_label = format!("c{channels}_r{spatial_radius}_t{radius}_centre");
                    assert_sliding_box_tiled_passes_tie_bound(&gpu, &centre_label, &centre_only, f16_search);

                    if channels == 1 {
                        let grain_case = SearchCase::synthetic(128, 96, 1, radius, spatial_radius, true);
                        let grain_label = format!("c1_r{spatial_radius}_t{radius}_grain");
                        assert_sliding_box_tiled_passes_tie_bound(
                            &gpu,
                            &grain_label,
                            &grain_case,
                            f16_search,
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn sliding_box_tiled_passes_tie_bound_on_odd_dimensions_and_flat_letterbox() {
    let gpu = test_gpu_client();
    let supports_f16 = gpu.properties().supports_f16;

    for (width, height) in [(37_u32, 29_u32), (65, 49), (130, 94)] {
        let case = SearchCase::synthetic(width, height, 1, 1, 9, false);
        let label = format!("odd_{width}x{height}_c1");
        assert_sliding_box_tiled_passes_tie_bound(&gpu, &label, &case, false);

        if supports_f16 {
            assert_sliding_box_tiled_passes_tie_bound(&gpu, &label, &case, true);
        }
    }

    let (width, height) = (130_u32, 94_u32);
    let mut flat = SearchCase::synthetic(width, height, 1, 1, 9, false);
    flat.ring.fill(0.5);
    flat.c_min = 2.0;
    assert_sliding_box_tiled_passes_tie_bound(&gpu, "flat_c1", &flat, false);

    let mut letterbox = SearchCase::synthetic(width, height, 1, 1, 9, false);
    let frames = 2 * letterbox.radius + 1;
    let pixels = (width * height) as usize;
    for slot in 0..frames as usize {
        for y in 0..height as usize {
            if y < 12 || y >= (height as usize - 12) {
                let row_start = slot * pixels + y * width as usize;
                let row_end = row_start + width as usize;
                letterbox.ring[row_start..row_end].fill(0.0);
            }
        }
    }
    letterbox.c_min = 2.0;
    assert_sliding_box_tiled_passes_tie_bound(&gpu, "letterbox_c1", &letterbox, false);

    if supports_f16 {
        assert_sliding_box_tiled_passes_tie_bound(&gpu, "flat_c1", &flat, true);
        assert_sliding_box_tiled_passes_tie_bound(&gpu, "letterbox_c1", &letterbox, true);
    }
}

#[test]
fn sliding_box_tiled_end_to_end_collab_psnr_exceeds_80_db() {
    let gpu = test_gpu_client();
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let sliding_box_tiled = SearchVariant(CollabVariant {
        centre: Centre::SlidingBoxTiled,
        ..CollabVariant::BASELINE
    });

    for channels in [1_u32, 2] {
        let case = SearchCase::synthetic(128, 96, channels, 2, 9, channels == 1);
        let want_f32 = run_split_collab_output(&gpu, &case, baseline, false);
        let got_f32 = run_split_collab_output(&gpu, &case, sliding_box_tiled, false);
        let diff_f32 = diff_plane(&want_f32, &got_f32);

        assert!(
            diff_f32.psnr >= 80.0 && diff_f32.max_abs < 1e-3,
            "c={channels} f32: psnr={:.2} dB max_abs={:.3e}",
            diff_f32.psnr,
            diff_f32.max_abs
        );

        if gpu.properties().supports_f16 {
            let base_f16 = run_split_collab_output(&gpu, &case, baseline, true);
            let tiled_f16 = run_split_collab_output(&gpu, &case, sliding_box_tiled, true);
            let base_vs_f32 = diff_plane(&want_f32, &base_f16);
            let tiled_vs_f32 = diff_plane(&want_f32, &tiled_f16);

            assert!(
                tiled_vs_f32.psnr + 1.0 >= base_vs_f32.psnr,
                "c={channels} f16 vs f32: sliding_box_tiled {:.2} dB < global {:.2} dB",
                tiled_vs_f32.psnr,
                base_vs_f32.psnr
            );
        }
    }
}

fn assert_sliding_box_wide_passes_tie_bound(
    gpu: &GpuClient,
    label: &str,
    case: &SearchCase,
    f16_search: bool,
) {
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let sliding_box_wide = SearchVariant(CollabVariant {
        centre: Centre::SlidingBoxWide,
        ..CollabVariant::BASELINE
    });

    let expected = run_search_mode(gpu, case, baseline, f16_search);
    let got = run_search_mode(gpu, case, sliding_box_wide, f16_search);

    let context = SearchVerifyContext {
        ring: &case.ring,
        neighbour_slots: &case.neighbour_slots,
        grain_autocov: case.grain_autocov.as_deref(),
        centre_slot: case.centre_slot,
        width: case.width,
        height: case.height,
        channels: case.channels,
        radius: case.radius,
        grid_frames: case.grid_frames,
        f16_search,
        tie_margin: SEARCH_TIE_MARGIN,
    };
    let verdict = verify_search_members(&expected, &got, &context);
    assert!(
        verdict.passed(),
        "{label} sliding_box_wide f16={f16_search}: {verdict:?}"
    );
}

#[test]
fn sliding_box_wide_passes_tie_bound_across_channels_radii_precision_and_volumes() {
    let gpu = test_gpu_client();
    let supports_f16 = gpu.properties().supports_f16;
    let modes: &[bool] = if supports_f16 { &[false, true] } else { &[false] };

    for &f16_search in modes {
        for channels in [1_u32, 2] {
            if channels == 2 && !f16_search {
                continue;
            }

            for spatial_radius in [4_u32, 9] {
                for radius in [1_u32, 2] {
                    let case = SearchCase::synthetic(128, 96, channels, radius, spatial_radius, false);
                    let label = format!("c{channels}_r{spatial_radius}_t{radius}_grid");
                    assert_sliding_box_wide_passes_tie_bound(&gpu, &label, &case, f16_search);

                    let mut centre_only =
                        SearchCase::synthetic(128, 96, channels, radius, spatial_radius, false);
                    centre_only.c_min = 2.0;
                    let centre_label = format!("c{channels}_r{spatial_radius}_t{radius}_centre");
                    assert_sliding_box_wide_passes_tie_bound(&gpu, &centre_label, &centre_only, f16_search);

                    if channels == 1 {
                        let grain_case = SearchCase::synthetic(128, 96, 1, radius, spatial_radius, true);
                        let grain_label = format!("c1_r{spatial_radius}_t{radius}_grain");
                        assert_sliding_box_wide_passes_tie_bound(&gpu, &grain_label, &grain_case, f16_search);
                    }
                }
            }
        }
    }
}

#[test]
fn sliding_box_wide_passes_tie_bound_on_odd_dimensions_and_flat_letterbox() {
    let gpu = test_gpu_client();
    let supports_f16 = gpu.properties().supports_f16;

    for (width, height) in [(37_u32, 29_u32), (65, 49), (130, 94), (256, 144)] {
        let case = SearchCase::synthetic(width, height, 1, 1, 9, false);
        let label = format!("odd_{width}x{height}_c1");
        assert_sliding_box_wide_passes_tie_bound(&gpu, &label, &case, false);

        if supports_f16 {
            assert_sliding_box_wide_passes_tie_bound(&gpu, &label, &case, true);

            let chroma_case = SearchCase::synthetic(width, height, 2, 1, 9, false);
            let chroma_label = format!("odd_{width}x{height}_c2");
            assert_sliding_box_wide_passes_tie_bound(&gpu, &chroma_label, &chroma_case, true);
        }
    }

    let (width, height) = (130_u32, 94_u32);
    let mut flat = SearchCase::synthetic(width, height, 1, 1, 9, false);
    flat.ring.fill(0.5);
    flat.c_min = 2.0;
    assert_sliding_box_wide_passes_tie_bound(&gpu, "flat_c1", &flat, false);

    let mut letterbox = SearchCase::synthetic(width, height, 1, 1, 9, false);
    let frames = 2 * letterbox.radius + 1;
    let pixels = (width * height) as usize;
    for slot in 0..frames as usize {
        for y in 0..height as usize {
            if y < 12 || y >= (height as usize - 12) {
                let row_start = slot * pixels + y * width as usize;
                let row_end = row_start + width as usize;
                letterbox.ring[row_start..row_end].fill(0.0);
            }
        }
    }
    letterbox.c_min = 2.0;
    assert_sliding_box_wide_passes_tie_bound(&gpu, "letterbox_c1", &letterbox, false);

    if supports_f16 {
        assert_sliding_box_wide_passes_tie_bound(&gpu, "flat_c1", &flat, true);
        assert_sliding_box_wide_passes_tie_bound(&gpu, "letterbox_c1", &letterbox, true);
    }
}

#[test]
fn sliding_box_wide_end_to_end_collab_psnr_exceeds_80_db() {
    let gpu = test_gpu_client();
    let baseline = SearchVariant(CollabVariant::BASELINE);
    let sliding_box_wide = SearchVariant(CollabVariant {
        centre: Centre::SlidingBoxWide,
        ..CollabVariant::BASELINE
    });

    let luma = SearchCase::synthetic(128, 96, 1, 2, 9, true);
    let want_luma = run_split_collab_output(&gpu, &luma, baseline, false);
    let got_luma = run_split_collab_output(&gpu, &luma, sliding_box_wide, false);
    let diff_luma = diff_plane(&want_luma, &got_luma);
    assert!(
        diff_luma.psnr >= 80.0 && diff_luma.max_abs < 1e-3,
        "c=1 f32: psnr={:.2} dB max_abs={:.3e}",
        diff_luma.psnr,
        diff_luma.max_abs
    );

    if gpu.properties().supports_f16 {
        for channels in [1_u32, 2] {
            let case = SearchCase::synthetic(128, 96, channels, 2, 9, channels == 1);
            let want_f32 = run_split_collab_output(&gpu, &case, baseline, false);
            let base_f16 = run_split_collab_output(&gpu, &case, baseline, true);
            let wide_f16 = run_split_collab_output(&gpu, &case, sliding_box_wide, true);
            let base_vs_f32 = diff_plane(&want_f32, &base_f16);
            let wide_vs_f32 = diff_plane(&want_f32, &wide_f16);

            assert!(
                wide_vs_f32.psnr + 1.0 >= base_vs_f32.psnr,
                "c={channels} f16 vs f32: sliding_box_wide {:.2} dB < global {:.2} dB",
                wide_vs_f32.psnr,
                base_vs_f32.psnr
            );
        }
    }
}
