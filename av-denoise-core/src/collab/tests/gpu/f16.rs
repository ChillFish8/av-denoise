use std::collections::HashSet;

use bytemuck::{Pod, Zeroable};
use cubecl::prelude::*;
use half::f16;

use super::COLLAB_PARITY_SIZES;
use super::search::SearchCase;
use super::ties::{TieRule, assert_member_parity};
use crate::collab::geometry::{fused_cubes_x, ref_count, ref_pos, refs_along};
use crate::collab::gpu::search::CollabSearchLaunch;
use crate::collab::gpu::{CollabEntryKey, CollabKind, RadiusBucket, SearchType, collab_entry_name};
use crate::collab::kernels::fused::{Centre, CollabVariant, MEMBER_WORDS, Walk, collab_search};
use crate::collab::kernels::group::{unpack_pos_host, unpack_t_host};
use crate::collab::{SEARCH_GROUPS, supports_f16_search};
use crate::gpu::parity::{assert_bits_eq, cubecl_client, read_cubecl_u32};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, OpenOptions, WORD_BYTES, shader_index};
use crate::noise::GRAIN_AUTOCOV_WORDS;
use crate::testing::{test_gpu_client, test_gpu_client_with};
use crate::tune::SiteCandidate;
use crate::tune::sites::SearchVariant;

/// Push constants for `collab_fma_f16_probe`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FmaF16ProbeParams {
    /// Number of input triples to evaluate.
    count: u32,
}

fn upload_ro<T: Pod>(client: &GpuClient, values: &[T]) -> GpuBuffer {
    client.upload_read_only(values).expect("upload buffer")
}

/// Converts f32 ring samples to f16 in host precision.
fn to_f16_ring(ring: &[f32]) -> Vec<f16> {
    ring.iter().map(|&value| f16::from_f32(value)).collect()
}

/// Opens a rust-gpu client with f16 support forced off.
fn client_without_f16() -> GpuClient {
    let options = OpenOptions {
        disable_f16: true,
        ..OpenOptions::default()
    };
    test_gpu_client_with(options)
}

/// Runs f16 `collab_search` on rust-gpu and reads back the member words.
fn run_search_f16_rust_gpu(client: &GpuClient, case: &SearchCase, variant: SearchVariant) -> Vec<u32> {
    let f16_ring = to_f16_ring(&case.ring);
    let ring = upload_ro(client, &case.ring);
    let search_ring = upload_ro(client, &f16_ring);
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
        search_ring: Some(&search_ring),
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
        .expect("run_collab_search f16 failed");

    client.read(&members).expect("read members")
}

/// Runs f16 `collab_search` on CubeCL and reads back the member words.
fn run_search_f16_cubecl(client: &Client, case: &SearchCase, variant: SearchVariant) -> Vec<u32> {
    let f16_ring = to_f16_ring(&case.ring);
    let ring_bytes = f32::as_bytes(&case.ring);
    let search_bytes = f16::as_bytes(&f16_ring);
    let mv_bytes = i32::as_bytes(&case.mv_field);
    let conf_bytes = f32::as_bytes(&case.confidence);
    let slots_bytes = u32::as_bytes(&case.neighbour_slots);

    let grain_data = case
        .grain_autocov
        .clone()
        .unwrap_or_else(|| vec![0.0_f32; GRAIN_AUTOCOV_WORDS as usize]);
    let grain_bytes = f32::as_bytes(&grain_data);

    let ring = client.create_from_slice(ring_bytes);
    let search_ring = client.create_from_slice(search_bytes);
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
        collab_search::launch_unchecked::<f16>(
            client,
            cube_count,
            cube_dim,
            channels,
            BufferArg::from_raw_parts(ring, case.ring.len()),
            BufferArg::from_raw_parts(search_ring, channels),
            BufferArg::from_raw_parts(mv_field, case.mv_field.len()),
            BufferArg::from_raw_parts(confidence, case.confidence.len()),
            BufferArg::from_raw_parts(neighbour_slots, case.neighbour_slots.len()),
            BufferArg::from_raw_parts(grain_autocov, GRAIN_AUTOCOV_WORDS as usize),
            BufferArg::from_raw_parts(members.clone(), words),
            case.centre_slot,
            case.c_min,
            true,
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

/// Builds `(a, b, c)` triples whose exact `a * b + c` fits in f64, including double-rounding traps.
fn fma_f16_test_triples() -> Vec<(f16, f16, f16)> {
    let mut triples = Vec::new();

    // Crafted cases where rounding `a * b` to f16 before adding `c` differs from single-rounded FMA.
    for mantissa_a in 1_u16..16 {
        let a_bits = (15_u16 << 10) | mantissa_a;
        let a = f16::from_bits(a_bits);

        for mantissa_b in 1_u16..16 {
            let b_bits = (15_u16 << 10) | mantissa_b;
            let b = f16::from_bits(b_bits);
            let neg_prod = f16::from_f64(-(f64::from(a) * f64::from(b)));

            triples.push((a, b, neg_prod));
            triples.push((a, b, f16::from_f32(-1.0)));
        }
    }

    // Sweep exponents within +-8 around 1.0, where `a * b + c` is exact in f64.
    let exponents: [i32; 9] = [-8, -6, -4, -2, 0, 2, 4, 6, 8];
    let mantissas: [u16; 4] = [0x000, 0x155, 0x2ab, 0x3ff];
    for &exp_a in &exponents {
        let biased_a = (15 + exp_a) as u16;
        for &m_a in &mantissas {
            let a = f16::from_bits((biased_a << 10) | m_a);
            let biased_b = (15 - exp_a / 2) as u16;
            let b = f16::from_bits((biased_b << 10) | 0x201);
            let biased_c = (15 + exp_a / 2) as u16;
            let c = f16::from_bits((1_u16 << 15) | (biased_c << 10) | 0x101);
            triples.push((a, b, c));
        }
    }

    triples
}

#[test]
fn fma_f16_rounds_once() {
    let gpu = test_gpu_client();
    if !gpu.properties().supports_f16 {
        return;
    }

    let triples = fma_f16_test_triples();
    let count = triples.len() as u32;

    let mut a_vals = Vec::with_capacity(triples.len());
    let mut b_vals = Vec::with_capacity(triples.len());
    let mut c_vals = Vec::with_capacity(triples.len());
    let mut expected = Vec::with_capacity(triples.len());
    let mut double_round_diffs = 0_usize;

    for &(a, b, c) in &triples {
        a_vals.push(a);
        b_vals.push(b);
        c_vals.push(c);

        let exact = f64::from(a) * f64::from(b) + f64::from(c);
        let fused = f16::from_f64(exact);
        let prod_rounded = f16::from_f64(f64::from(a) * f64::from(b));
        let unfused = f16::from_f64(f64::from(prod_rounded) + f64::from(c));
        if fused.to_bits() != unfused.to_bits() {
            double_round_diffs += 1;
        }

        expected.push(fused);
    }

    assert!(
        double_round_diffs >= 16,
        "test table must exercise double-rounding divergence, found {double_round_diffs}"
    );

    let kernel = shader_index::ALL
        .iter()
        .copied()
        .find(|entry| entry.name == "collab_fma_f16_probe")
        .expect("collab_fma_f16_probe missing from shader index");

    let a_buf = upload_ro(&gpu, &a_vals);
    let b_buf = upload_ro(&gpu, &b_vals);
    let c_buf = upload_ro(&gpu, &c_vals);
    let out_bytes = (triples.len() * size_of::<f16>()) as u64;
    let out_buf = gpu.alloc(out_bytes).expect("alloc output");

    let params = FmaF16ProbeParams { count };
    let push_bytes = bytemuck::bytes_of(&params);
    let bindings = [a_buf.whole(), b_buf.whole(), c_buf.whole(), out_buf.whole()];
    let groups_x = count.div_ceil(64);

    let launch = Launch {
        kernel,
        spec: &[],
        push: push_bytes,
        bindings: &bindings,
        groups: [groups_x, 1, 1],
    };
    gpu.dispatch(&launch).expect("dispatch collab_fma_f16_probe");

    let got: Vec<f16> = gpu.read(&out_buf).expect("read fma_f16 output");
    for (index, (&exp, &actual)) in expected.iter().zip(got.iter()).enumerate() {
        assert_eq!(
            actual.to_bits(),
            exp.to_bits(),
            "fma_f16 mismatch at index {index}: a={:?} b={:?} c={:?} expected={:?} got={:?}",
            a_vals[index],
            b_vals[index],
            c_vals[index],
            exp,
            actual,
        );
    }
}

#[test]
fn f16_chroma_pairing_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    if !supports_f16_search(&cubecl) || !gpu.properties().supports_f16 {
        return;
    }

    let baseline = SearchVariant(CollabVariant::BASELINE);
    let tiled = SearchVariant(CollabVariant {
        centre: Centre::Tiled,
        ..CollabVariant::BASELINE
    });

    for &(width, height) in &COLLAB_PARITY_SIZES[1..] {
        let case = SearchCase::synthetic(width, height, 2, 2, 9, false);
        let fixture = case.fixture();

        for variant in [baseline, tiled] {
            let expected = run_search_f16_cubecl(&cubecl, &case, variant);
            let got = run_search_f16_rust_gpu(&gpu, &case, variant);
            let label = format!("f16 chroma {width}x{height} {:?}", variant.0);
            assert_member_parity(&label, &case.ring, &expected, &got, &fixture, TieRule::F16);
        }
    }
}

#[test]
fn f16_workgroup_tile_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    if !supports_f16_search(&cubecl) || !gpu.properties().supports_f16 {
        return;
    }

    let tiled = SearchVariant(CollabVariant {
        centre: Centre::Tiled,
        ..CollabVariant::BASELINE
    });

    for spatial_radius in [9_u32, 16] {
        for channels in [1_u32, 2] {
            let grain = channels == 1;
            let case = SearchCase::synthetic(64, 48, channels, 2, spatial_radius, grain);
            let fixture = case.fixture();
            let expected = run_search_f16_cubecl(&cubecl, &case, tiled);
            let got = run_search_f16_rust_gpu(&gpu, &case, tiled);
            let label = format!("f16 tile sr={spatial_radius} c={channels}");
            assert_member_parity(&label, &case.ring, &expected, &got, &fixture, TieRule::F16);
        }
    }
}

#[test]
fn f16_sliding_window_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    if !supports_f16_search(&cubecl) || !gpu.properties().supports_f16 {
        return;
    }

    let sliding_clipped = SearchVariant(CollabVariant {
        walk: Walk::Clipped,
        centre: Centre::Sliding,
        ..CollabVariant::BASELINE
    });
    let sliding_uniform = SearchVariant(CollabVariant {
        walk: Walk::Uniform,
        centre: Centre::Sliding,
        ..CollabVariant::BASELINE
    });

    for channels in [1_u32, 2] {
        let grain = channels == 1;
        for &(width, height) in &COLLAB_PARITY_SIZES[1..] {
            let case = SearchCase::synthetic(width, height, channels, 2, 9, grain);
            let fixture = case.fixture();

            for variant in [sliding_clipped, sliding_uniform] {
                let expected = run_search_f16_cubecl(&cubecl, &case, variant);
                let got = run_search_f16_rust_gpu(&gpu, &case, variant);
                let label = format!("f16 sliding {width}x{height} c={channels} {:?}", variant.0);
                assert_member_parity(&label, &case.ring, &expected, &got, &fixture, TieRule::F16);
            }
        }
    }
}

#[test]
fn f16_search_members_match_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    if !supports_f16_search(&cubecl) || !gpu.properties().supports_f16 {
        return;
    }

    let baseline = SearchVariant(CollabVariant::BASELINE);

    for channels in [1_u32, 2] {
        for radius in [1_u32, 2] {
            let grain = channels == 1;

            for &(width, height) in &COLLAB_PARITY_SIZES[1..] {
                let case = SearchCase::synthetic(width, height, channels, radius, 9, grain);
                let fixture = case.fixture();

                for &variant in SearchVariant::ALL {
                    let expected = run_search_f16_cubecl(&cubecl, &case, variant);
                    let got = run_search_f16_rust_gpu(&gpu, &case, variant);
                    let label = format!(
                        "f16 search {width}x{height} c={channels} r={radius} {:?}",
                        variant.0
                    );
                    assert_member_parity(&label, &case.ring, &expected, &got, &fixture, TieRule::F16);
                }
            }

            let (width, height) = COLLAB_PARITY_SIZES[0];
            let case = SearchCase::synthetic(width, height, channels, radius, 9, grain);
            let fixture = case.fixture();
            let expected = run_search_f16_cubecl(&cubecl, &case, baseline);
            let got = run_search_f16_rust_gpu(&gpu, &case, baseline);
            let label = format!("f16 search {width}x{height} c={channels} r={radius} baseline");
            assert_member_parity(&label, &case.ring, &expected, &got, &fixture, TieRule::F16);
        }
    }
}

#[test]
fn parity_covers_every_f16_search_entry() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    if !supports_f16_search(&cubecl) || !gpu.properties().supports_f16 {
        return;
    }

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
            search: SearchType::F16,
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
        let expected = run_search_f16_cubecl(&cubecl, &case, variant);
        let got = run_search_f16_rust_gpu(&gpu, &case, variant);
        assert_member_parity(entry_name, &case.ring, &expected, &got, &fixture, TieRule::F16);
    }

    let indexed: HashSet<&str> = shader_index::ALL
        .iter()
        .map(|entry| entry.name)
        .filter(|name| name.starts_with("collab_search_") && name.contains("_f16"))
        .collect();

    assert_eq!(covered.len(), 7, "expected 7 f16 collab_search entries");
    assert_eq!(
        indexed, covered,
        "indexed f16 search entries differ from covered set"
    );
}

#[test]
fn f32_search_entries_need_no_f16() {
    let mut f32_count = 0_usize;
    let mut f16_count = 0_usize;

    for entry in shader_index::ALL {
        if !entry.name.starts_with("collab_") {
            continue;
        }

        let is_f16_entry = entry.name.contains("_f16");
        if is_f16_entry {
            assert!(entry.needs_f16, "{} must require f16", entry.name);
            if entry.name.starts_with("collab_search_") {
                f16_count += 1;
            }
        } else {
            assert!(!entry.needs_f16, "{} must not require f16", entry.name);
            if entry.name.starts_with("collab_search_") {
                f32_count += 1;
            }
        }
    }

    assert_eq!(f32_count, 7, "expected 7 f32 collab_search entries");
    assert_eq!(f16_count, 7, "expected 7 f16 collab_search entries");
}

#[test]
fn f16_entries_are_refused_without_f16() {
    let gpu = client_without_f16();
    assert!(!gpu.properties().supports_f16);

    let baseline = SearchVariant(CollabVariant::BASELINE);
    let tiled = SearchVariant(CollabVariant {
        centre: Centre::Tiled,
        ..CollabVariant::BASELINE
    });

    // f32 search still launches and runs cleanly when f16 is disabled.
    let f32_case = SearchCase::synthetic(32, 32, 1, 1, 9, false);
    let f32_ring = upload_ro(&gpu, &f32_case.ring);
    let f32_mv = upload_ro(&gpu, &f32_case.mv_field);
    let f32_conf = upload_ro(&gpu, &f32_case.confidence);
    let f32_slots = upload_ro(&gpu, &f32_case.neighbour_slots);
    let f32_refs = ref_count(f32_case.width, f32_case.height);
    let f32_members = gpu
        .alloc((f32_refs * MEMBER_WORDS as usize) as u64 * WORD_BYTES)
        .expect("alloc f32 members");

    let f32_launch = CollabSearchLaunch {
        ring: &f32_ring,
        search_ring: None,
        mv_field: &f32_mv,
        confidence: &f32_conf,
        neighbour_slots: &f32_slots,
        grain_autocov: None,
        members: &f32_members,
        centre_slot: f32_case.centre_slot,
        c_min: f32_case.c_min,
        radius: f32_case.radius,
        grid_frames: f32_case.grid_frames,
        mv_stride: f32_case.mv_stride,
        conf_stride: f32_case.conf_stride,
        blk_step: f32_case.blk_step,
        blksize: f32_case.blksize,
        blocks_x: f32_case.blocks_x,
        blocks_y: f32_case.blocks_y,
        width: f32_case.width,
        height: f32_case.height,
        channels: f32_case.channels,
        spatial_radius: f32_case.spatial_radius,
    };
    gpu.run_collab_search(&f32_launch, baseline)
        .expect("f32 search must run without f16");

    // Every f16 search entry is refused with MissingFeature before pipeline compilation.
    let f16_cases = [
        (1_u32, 9_u32, baseline),
        (1, 16, baseline),
        (2, 9, baseline),
        (1, 9, tiled),
        (1, 16, tiled),
        (2, 9, tiled),
        (2, 16, tiled),
    ];
    let builds_before = gpu.pipeline_builds();

    for (channels, spatial_radius, variant) in f16_cases {
        let case = SearchCase::synthetic(32, 32, channels, 1, spatial_radius, false);
        let f16_ring = to_f16_ring(&case.ring);
        let ring = upload_ro(&gpu, &case.ring);
        let search_ring = upload_ro(&gpu, &f16_ring);
        let mv_field = upload_ro(&gpu, &case.mv_field);
        let confidence = upload_ro(&gpu, &case.confidence);
        let neighbour_slots = upload_ro(&gpu, &case.neighbour_slots);
        let refs = ref_count(case.width, case.height);
        let members = gpu
            .alloc((refs * MEMBER_WORDS as usize) as u64 * WORD_BYTES)
            .expect("alloc members");

        let launch = CollabSearchLaunch {
            ring: &ring,
            search_ring: Some(&search_ring),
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
            spatial_radius: case.spatial_radius,
        };
        let error = gpu
            .run_collab_search(&launch, variant)
            .expect_err("f16 entry must be refused when f16 is disabled");

        assert!(
            matches!(error, GpuError::MissingFeature { feature: "f16", .. }),
            "unexpected error for c={channels} sr={spatial_radius}: {error:?}"
        );
    }

    assert_eq!(
        gpu.pipeline_builds(),
        builds_before,
        "refused f16 entries must not compile pipelines"
    );
}

#[test]
fn every_f16_search_variant_writes_the_baseline_members_on_rust_gpu() {
    let gpu = test_gpu_client();
    if !gpu.properties().supports_f16 {
        return;
    }

    let baseline = SearchVariant(CollabVariant::BASELINE);
    for channels in [1_u32, 2] {
        for grain in [false, true] {
            if grain && channels != 1 {
                continue;
            }

            let case = SearchCase::synthetic(64, 48, channels, 2, 9, grain);
            let want = run_search_f16_rust_gpu(&gpu, &case, baseline);

            for &variant in SearchVariant::ALL {
                let got = run_search_f16_rust_gpu(&gpu, &case, variant);
                let label = format!("f16 variant c={channels} grain={grain} {:?}", variant.0);
                assert_bits_eq(&label, &want, &got);
            }
        }
    }
}

#[test]
fn f16_grain_matching_changes_search_groups_on_rust_gpu() {
    let gpu = test_gpu_client();
    if !gpu.properties().supports_f16 {
        return;
    }

    let baseline = SearchVariant(CollabVariant::BASELINE);
    let plain = SearchCase::synthetic(64, 48, 1, 2, 9, false);
    let grain = SearchCase::synthetic(64, 48, 1, 2, 9, true);

    let plain_words = run_search_f16_rust_gpu(&gpu, &plain, baseline);
    let grain_words = run_search_f16_rust_gpu(&gpu, &grain, baseline);
    assert_ne!(plain_words, grain_words);
}

#[test]
fn f16_reference_patch_is_always_first_member_on_rust_gpu() {
    let gpu = test_gpu_client();
    if !gpu.properties().supports_f16 {
        return;
    }

    let baseline = SearchVariant(CollabVariant::BASELINE);
    let case = SearchCase::synthetic(64, 48, 1, 2, 9, false);
    let words = run_search_f16_rust_gpu(&gpu, &case, baseline);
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
