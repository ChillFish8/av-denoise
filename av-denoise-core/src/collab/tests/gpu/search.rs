use std::collections::HashSet;

use bytemuck::Pod;
use cubecl::prelude::*;

use super::COLLAB_PARITY_SIZES;
use super::ties::{SearchFixture, TieRule, assert_member_parity};
use crate::bench_api::grain_autocov::decaying_grain_table;
use crate::collab::geometry::{fused_cubes_x, ref_count, ref_pos, refs_along};
use crate::collab::gpu::search::CollabSearchLaunch;
use crate::collab::gpu::{CollabEntryKey, CollabKind, RadiusBucket, SearchType, collab_entry_name};
use crate::collab::kernels::fused::{
    Centre,
    CollabVariant,
    GROUP_SIZE_MASK,
    GROUP_USES_GRID,
    MEMBER_WORDS,
    Walk,
    collab_search,
};
use crate::collab::kernels::group::{unpack_pos_host, unpack_t_host};
use crate::collab::{MAX_K, PATCH_SIZE, SEARCH_GROUPS, STEP, grid_frames};
use crate::gpu::parity::{assert_bits_eq, cubecl_client, read_cubecl_u32};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES, shader_index};
use crate::noise::GRAIN_AUTOCOV_WORDS;
use crate::testing::test_gpu_client;
use crate::tune::SiteCandidate;
use crate::tune::sites::SearchVariant;

/// Motion block step used in search fixtures.
pub(super) const BLK_STEP: u32 = 8;

/// Motion block size used in search fixtures.
pub(super) const BLKSIZE: u32 = 16;

/// Grain level large enough to reorder centre candidates on synthetic fixtures.
pub(super) const TEST_GRAIN_LEVEL: f32 = 0.08;

/// Synthetic inputs for a single `collab_search` dispatch shared by CubeCL and rust-gpu.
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

    /// Host distance fixture matching this case.
    pub(super) fn fixture(&self) -> SearchFixture {
        SearchFixture {
            width: self.width,
            height: self.height,
            channels: self.channels,
            grid_frames: self.grid_frames,
            centre_slot: self.centre_slot,
            neighbour_slots: self.neighbour_slots.clone(),
            grain_autocov: self.grain_autocov.clone(),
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

/// Runs `collab_search` on CubeCL and reads back the member words.
fn run_search_cubecl(client: &Client, case: &SearchCase, variant: SearchVariant) -> Vec<u32> {
    let ring_bytes = f32::as_bytes(&case.ring);
    let mv_bytes = i32::as_bytes(&case.mv_field);
    let conf_bytes = f32::as_bytes(&case.confidence);
    let slots_bytes = u32::as_bytes(&case.neighbour_slots);

    let grain_data = case
        .grain_autocov
        .clone()
        .unwrap_or_else(|| vec![0.0_f32; GRAIN_AUTOCOV_WORDS as usize]);
    let grain_bytes = f32::as_bytes(&grain_data);

    let ring = client.create_from_slice(ring_bytes);
    let mv_field = client.create_from_slice(mv_bytes);
    let confidence = client.create_from_slice(conf_bytes);
    let neighbour_slots = client.create_from_slice(slots_bytes);
    let grain_autocov = client.create_from_slice(grain_bytes);

    let refs = ref_count(case.width, case.height);
    let words = refs * MEMBER_WORDS as usize;
    let members = client.empty(words * size_of::<u32>());

    let refs_x = refs_along(case.width);
    let refs_y = refs_along(case.height);
    let cubes_x = fused_cubes_x(case.width, SEARCH_GROUPS);
    let cube_count = CubeCount::new_2d(cubes_x, refs_y);
    let cube_dim = CubeDim::new_1d(variant.0.lanes());
    let channels = case.channels as usize;

    unsafe {
        collab_search::launch_unchecked::<f32>(
            client,
            cube_count,
            cube_dim,
            channels,
            BufferArg::from_raw_parts(ring.clone(), case.ring.len()),
            BufferArg::from_raw_parts(ring, channels),
            BufferArg::from_raw_parts(mv_field, case.mv_field.len()),
            BufferArg::from_raw_parts(confidence, case.confidence.len()),
            BufferArg::from_raw_parts(neighbour_slots, case.neighbour_slots.len()),
            BufferArg::from_raw_parts(grain_autocov, GRAIN_AUTOCOV_WORDS as usize),
            BufferArg::from_raw_parts(members.clone(), words),
            case.centre_slot,
            case.c_min,
            false,
            case.radius,
            case.grid_frames,
            case.mv_stride,
            case.conf_stride,
            case.blk_step,
            case.blksize,
            case.blocks_x,
            case.blocks_y,
            case.width,
            case.height,
            case.channels,
            case.spatial_radius,
            refs_x,
            case.grain_autocov.is_some(),
            variant.0,
        );
    }

    let raw = read_cubecl_u32(client, &members);
    raw[..words].to_vec()
}

#[test]
fn search_members_match_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let baseline = SearchVariant(CollabVariant::BASELINE);

    for channels in [1_u32, 2] {
        for radius in [1_u32, 2] {
            let grain = channels == 1;

            for &(width, height) in &COLLAB_PARITY_SIZES[1..] {
                let case = SearchCase::synthetic(width, height, channels, radius, 9, grain);
                let fixture = case.fixture();

                for &variant in SearchVariant::ALL {
                    let expected = run_search_cubecl(&cubecl, &case, variant);
                    let got = run_search_rust_gpu(&gpu, &case, variant);
                    let label = format!("search {width}x{height} c={channels} r={radius} {:?}", variant.0);
                    assert_member_parity(&label, &case.ring, &expected, &got, &fixture, TieRule::F32);
                }
            }

            let (width, height) = COLLAB_PARITY_SIZES[0];
            let case = SearchCase::synthetic(width, height, channels, radius, 9, grain);
            let fixture = case.fixture();
            let expected = run_search_cubecl(&cubecl, &case, baseline);
            let got = run_search_rust_gpu(&gpu, &case, baseline);
            let label = format!("search {width}x{height} c={channels} r={radius} baseline");
            assert_member_parity(&label, &case.ring, &expected, &got, &fixture, TieRule::F32);
        }
    }
}

#[test]
fn every_radius_bucket_edge_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let tiled_variant = SearchVariant(CollabVariant {
        centre: Centre::Tiled,
        ..CollabVariant::BASELINE
    });
    let sliding_uniform = SearchVariant(CollabVariant {
        walk: Walk::Uniform,
        centre: Centre::Sliding,
        ..CollabVariant::BASELINE
    });

    for spatial_radius in [1_u32, 9, 10, 16] {
        for channels in [1_u32, 2] {
            let grain = channels == 1;
            let case = SearchCase::synthetic(64, 48, channels, 2, spatial_radius, grain);
            let fixture = case.fixture();

            for variant in [tiled_variant, sliding_uniform] {
                let expected = run_search_cubecl(&cubecl, &case, variant);
                let got = run_search_rust_gpu(&gpu, &case, variant);
                let label = format!("bucket edge sr={spatial_radius} c={channels} {:?}", variant.0);
                assert_member_parity(&label, &case.ring, &expected, &got, &fixture, TieRule::F32);
            }
        }
    }

    for invalid_radius in [0_u32, 17] {
        let case = SearchCase::synthetic(32, 32, 1, 1, invalid_radius, false);
        let ring = upload_ro(&gpu, &case.ring);
        let mv_field = upload_ro(&gpu, &case.mv_field);
        let confidence = upload_ro(&gpu, &case.confidence);
        let neighbour_slots = upload_ro(&gpu, &case.neighbour_slots);
        let refs = ref_count(case.width, case.height);
        let members = gpu
            .alloc((refs * MEMBER_WORDS as usize) as u64 * WORD_BYTES)
            .expect("alloc members");

        let launch = CollabSearchLaunch {
            ring: &ring,
            search_ring: None,
            mv_field: &mv_field,
            confidence: &confidence,
            neighbour_slots: &neighbour_slots,
            grain_autocov: None,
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
            spatial_radius: invalid_radius,
        };
        let result = gpu.run_collab_search(&launch, tiled_variant);
        assert!(
            matches!(result, Err(GpuError::MissingVariant { .. })),
            "radius {invalid_radius} should fail, got {result:?}"
        );
    }
}

#[test]
fn flat_frame_ties_match_cubecl_exactly() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();

    let mut flat = SearchCase::synthetic(64, 48, 1, 2, 9, false);
    flat.ring.fill(0.5);

    let mut repeated = SearchCase::synthetic(64, 48, 1, 2, 9, false);
    let frames = 2 * repeated.radius + 1;
    for slot in 0..frames {
        for y in 0..repeated.height {
            for x in 0..repeated.width {
                let tile_val = ((y % PATCH_SIZE) * PATCH_SIZE + (x % PATCH_SIZE)) as f32 / 64.0;
                let idx = ((slot * repeated.height + y) * repeated.width + x) as usize;
                repeated.ring[idx] = tile_val;
            }
        }
    }

    for (name, case) in [("flat", &flat), ("repeated_8x8", &repeated)] {
        for &variant in SearchVariant::ALL {
            let expected = run_search_cubecl(&cubecl, case, variant);
            let got = run_search_rust_gpu(&gpu, case, variant);
            let label = format!("exact ties {name} {:?}", variant.0);
            assert_bits_eq(&label, &expected, &got);
        }
    }
}

#[test]
fn clipped_walk_divergent_groups_match_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let clipped_variants: Vec<SearchVariant> = SearchVariant::ALL
        .iter()
        .copied()
        .filter(|variant| variant.0.walk == Walk::Clipped)
        .collect();

    for &(width, height) in &[(41_u32, 23_u32), (641, 359)] {
        let case = SearchCase::synthetic(width, height, 1, 2, 9, true);
        let fixture = case.fixture();

        for &variant in &clipped_variants {
            let expected = run_search_cubecl(&cubecl, &case, variant);
            let got = run_search_rust_gpu(&gpu, &case, variant);
            let label = format!("divergent clipped {width}x{height} {:?}", variant.0);
            assert_member_parity(&label, &case.ring, &expected, &got, &fixture, TieRule::F32);
        }
    }
}

#[test]
fn small_fallback_groups_match_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let baseline = SearchVariant(CollabVariant::BASELINE);

    for channels in [1_u32, 2] {
        for (width, height) in [(8_u32, 8_u32), (10, 8), (10, 10)] {
            let case = SearchCase::synthetic(width, height, channels, 1, 1, false);
            let fixture = case.fixture();
            let expected = run_search_cubecl(&cubecl, &case, baseline);
            let got = run_search_rust_gpu(&gpu, &case, baseline);
            let label = format!("small fallback {width}x{height} c={channels}");
            assert_member_parity(&label, &case.ring, &expected, &got, &fixture, TieRule::F32);
        }
    }
}

#[test]
fn parity_covers_every_f32_search_entry() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();

    let mut covered = HashSet::new();
    let cases = [
        (1_u32, 9_u32, false, Centre::Global),
        (1, 16, false, Centre::Global),
        (2, 9, false, Centre::Global),
        (1, 9, true, Centre::Tiled),
        (1, 16, true, Centre::Tiled),
        (2, 9, true, Centre::Tiled),
        (2, 16, true, Centre::Tiled),
    ];

    for (channels, spatial_radius, tiled, centre) in cases {
        let bucket = RadiusBucket::for_radius(spatial_radius).expect("valid radius");
        let entry_bucket = if tiled | (channels == 1) {
            Some(bucket)
        } else {
            None
        };
        let key = CollabEntryKey {
            kind: CollabKind::Search,
            groups: SEARCH_GROUPS,
            channels,
            search: SearchType::F32,
            tiled,
            bucket: entry_bucket,
        };
        let entry_name = collab_entry_name(key).expect("entry name");
        covered.insert(entry_name);

        let variant = SearchVariant(CollabVariant {
            centre,
            ..CollabVariant::BASELINE
        });
        let case = SearchCase::synthetic(64, 48, channels, 2, spatial_radius, channels == 1);
        let fixture = case.fixture();
        let expected = run_search_cubecl(&cubecl, &case, variant);
        let got = run_search_rust_gpu(&gpu, &case, variant);
        assert_member_parity(entry_name, &case.ring, &expected, &got, &fixture, TieRule::F32);
    }

    let indexed: HashSet<&str> = shader_index::ALL
        .iter()
        .map(|entry| entry.name)
        .filter(|name| name.starts_with("collab_search_") && name.contains("_f32"))
        .collect();

    assert_eq!(covered.len(), 7, "expected 7 f32 collab_search entries");
    assert_eq!(
        indexed, covered,
        "indexed f32 search entries differ from covered set"
    );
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
