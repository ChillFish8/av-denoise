use cubecl::prelude::*;

use super::pixel::{PIXEL_OFFSETS, PixelCase, RING_SLOTS, SLOT_BWD, SLOT_FWD, SLOT_T, cubecl_pixel_grid};
use crate::gpu::parity::{assert_sum_parity, cubecl_client, read_cubecl};
use crate::gpu::{GpuApi, GpuClient, GpuError, WORD_BYTES};
use crate::nlmeans::gpu::NlmGeometry;
use crate::nlmeans::gpu::distance::{run_distance, run_distance_pair};
use crate::nlmeans::kernels::{nlm_distance, nlm_distance_pair};
use crate::nlmeans::tests::reference::pixel::{PairDistances, host_distance, host_distance_pair};
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::upload;

fn cubecl_distance(client: &Client, case: &PixelCase, frames: &[f32]) -> Vec<f32> {
    let geometry = case.geometry;
    let pixels = geometry.pixels() as usize;
    let dist_bytes = pixels * size_of::<f32>();
    let source = upload(client, frames);
    let dist = client.empty(dist_bytes);
    let (cube_count, cube_dim) = cubecl_pixel_grid(geometry);
    let (q_x, q_y) = case.offset;

    // SAFETY: the ring holds `frames.len()` values and `dist` one value per pixel.
    unsafe {
        let frames_arg = BufferArg::from_raw_parts(source, frames.len());
        let dist_arg = BufferArg::from_raw_parts(dist.clone(), pixels);
        nlm_distance::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            geometry.channels as usize,
            frames_arg,
            dist_arg,
            SLOT_T,
            q_x,
            q_y,
            geometry.width,
            geometry.height,
            geometry.channels,
        );
    }

    read_cubecl(client, dist)
}

fn rust_gpu_distance(client: &GpuClient, case: &PixelCase, frames: &[f32]) -> Result<Vec<f32>, GpuError> {
    let pixel_bytes = case.geometry.pixels() * WORD_BYTES;
    let source = client.upload_read_only(frames)?;
    let dist = client.alloc(pixel_bytes)?;

    run_distance(client, case.geometry, &source, &dist, SLOT_T, case.offset)?;

    client.read(&dist)
}

fn cubecl_distance_pair(client: &Client, case: &PixelCase, frames: &[f32]) -> PairDistances {
    let geometry = case.geometry;
    let pixels = geometry.pixels() as usize;
    let dist_bytes = pixels * size_of::<f32>();
    let source = upload(client, frames);
    let dist_fwd = client.empty(dist_bytes);
    let dist_bwd = client.empty(dist_bytes);
    let (cube_count, cube_dim) = cubecl_pixel_grid(geometry);
    let (q_x, q_y) = case.offset;

    // SAFETY: the ring holds `frames.len()` values and each distance buffer one value per pixel.
    unsafe {
        let frames_arg = BufferArg::from_raw_parts(source, frames.len());
        let fwd_arg = BufferArg::from_raw_parts(dist_fwd.clone(), pixels);
        let bwd_arg = BufferArg::from_raw_parts(dist_bwd.clone(), pixels);
        nlm_distance_pair::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            geometry.channels as usize,
            frames_arg,
            fwd_arg,
            bwd_arg,
            SLOT_T,
            SLOT_FWD,
            SLOT_BWD,
            q_x,
            q_y,
            geometry.width,
            geometry.height,
            geometry.channels,
        );
    }

    let forward = read_cubecl(client, dist_fwd);
    let backward = read_cubecl(client, dist_bwd);
    PairDistances { forward, backward }
}

fn rust_gpu_distance_pair(
    client: &GpuClient,
    case: &PixelCase,
    frames: &[f32],
) -> Result<PairDistances, GpuError> {
    let pixel_bytes = case.geometry.pixels() * WORD_BYTES;
    let source = client.upload_read_only(frames)?;
    let dist_fwd = client.alloc(pixel_bytes)?;
    let dist_bwd = client.alloc(pixel_bytes)?;

    run_distance_pair(
        client,
        case.geometry,
        &source,
        &dist_fwd,
        &dist_bwd,
        SLOT_T,
        SLOT_FWD,
        SLOT_BWD,
        case.offset,
    )?;

    let forward = client.read(&dist_fwd)?;
    let backward = client.read(&dist_bwd)?;
    Ok(PairDistances { forward, backward })
}

fn assert_pair_parity(api: GpuApi, label: &str, expected: &PairDistances, got: &PairDistances) {
    let fwd_label = format!("{label} forward");
    assert_sum_parity(api, &fwd_label, &expected.forward, &got.forward);
    let bwd_label = format!("{label} backward");
    assert_sum_parity(api, &bwd_label, &expected.backward, &got.backward);
}

#[test]
fn distance_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();

    for case in PixelCase::parity_cases() {
        for ring in case.rings() {
            let expected = cubecl_distance(&cubecl, &case, &ring.frames);
            let distances = rust_gpu_distance(&gpu, &case, &ring.frames);
            let got = distances.expect("the rust-gpu distance runs");

            let label = case.label(ring.name);
            assert_sum_parity(api, &label, &expected, &got);
        }
    }
}

#[test]
fn distance_pair_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();

    for case in PixelCase::parity_cases() {
        for ring in case.rings() {
            let expected = cubecl_distance_pair(&cubecl, &case, &ring.frames);
            let distances = rust_gpu_distance_pair(&gpu, &case, &ring.frames);
            let got = distances.expect("the rust-gpu distance pair runs");

            let label = case.label(ring.name);
            assert_pair_parity(api, &label, &expected, &got);
        }
    }
}

#[test]
fn distance_matches_host_reference() {
    let gpu = test_gpu_client();
    let api = gpu.api();

    for case in PixelCase::host_cases() {
        let frames = case.ring();
        let expected = host_distance(&frames, case.geometry, SLOT_T, case.offset);
        let distances = rust_gpu_distance(&gpu, &case, &frames);
        let got = distances.expect("the rust-gpu distance runs");

        let label = case.label("ring");
        assert_sum_parity(api, &label, &expected, &got);
    }
}

#[test]
fn distance_pair_matches_host_reference() {
    let gpu = test_gpu_client();
    let api = gpu.api();

    for case in PixelCase::host_cases() {
        let frames = case.ring();
        let expected = host_distance_pair(&frames, case.geometry, SLOT_T, SLOT_FWD, SLOT_BWD, case.offset);
        let distances = rust_gpu_distance_pair(&gpu, &case, &frames);
        let got = distances.expect("the rust-gpu distance pair runs");

        let label = case.label("ring");
        assert_pair_parity(api, &label, &expected, &got);
    }
}

#[test]
fn distance_slot_past_the_ring_is_refused() {
    let gpu = test_gpu_client();
    let geometry = NlmGeometry {
        width: 96,
        height: 64,
        channels: 2,
    };
    let case = PixelCase {
        geometry,
        offset: PIXEL_OFFSETS[1],
    };
    let frames = case.ring();
    let source = gpu.upload_read_only(&frames).expect("upload the ring");
    let pixel_bytes = geometry.pixels() * WORD_BYTES;
    let dist = gpu.alloc(pixel_bytes).expect("allocate the distances");

    let refused = run_distance(&gpu, geometry, &source, &dist, RING_SLOTS, case.offset);
    assert!(
        matches!(refused, Err(GpuError::LaunchMismatch { .. })),
        "a slot past the ring gave {refused:?}"
    );
}

#[test]
fn distance_wrappers_refuse_bad_channels_and_slots() {
    let gpu = test_gpu_client();
    let geometry = NlmGeometry {
        width: 96,
        height: 64,
        channels: 2,
    };
    let three_channels = NlmGeometry {
        channels: 3,
        ..geometry
    };
    let case = PixelCase {
        geometry,
        offset: PIXEL_OFFSETS[1],
    };
    let frames = case.ring();
    let source = gpu.upload_read_only(&frames).expect("upload the ring");
    let pixel_bytes = geometry.pixels() * WORD_BYTES;
    let dist_fwd = gpu.alloc(pixel_bytes).expect("allocate the forward distances");
    let dist_bwd = gpu.alloc(pixel_bytes).expect("allocate the backward distances");

    let refused = run_distance(&gpu, three_channels, &source, &dist_fwd, SLOT_T, case.offset);
    assert!(
        matches!(refused, Err(GpuError::ChannelCount { .. })),
        "a distance of 3 channels gave {refused:?}"
    );

    let refused = run_distance_pair(
        &gpu,
        three_channels,
        &source,
        &dist_fwd,
        &dist_bwd,
        SLOT_T,
        SLOT_FWD,
        SLOT_BWD,
        case.offset,
    );
    assert!(
        matches!(refused, Err(GpuError::ChannelCount { .. })),
        "a distance pair of 3 channels gave {refused:?}"
    );

    let slot_sets = [
        ("centre", [RING_SLOTS, SLOT_FWD, SLOT_BWD]),
        ("forward", [SLOT_T, RING_SLOTS, SLOT_BWD]),
        ("backward", [SLOT_T, SLOT_FWD, RING_SLOTS]),
    ];
    for (name, [frame_t, frame_fwd, frame_bwd]) in slot_sets {
        let refused = run_distance_pair(
            &gpu,
            geometry,
            &source,
            &dist_fwd,
            &dist_bwd,
            frame_t,
            frame_fwd,
            frame_bwd,
            case.offset,
        );
        assert!(
            matches!(refused, Err(GpuError::LaunchMismatch { .. })),
            "a {name} slot past the ring gave {refused:?}"
        );
    }
}
