use cubecl::prelude::*;

use crate::gpu::parity::{assert_sum_parity, cubecl_client, read_cubecl};
use crate::gpu::{GpuClient, GpuError};
use crate::motion::gpu::pass::plane::run_frame_plane;
use crate::motion::pass::kernels::pass_frame_plane;
use crate::motion::pass::tests::plane::{
    PIXELS,
    SENTINEL,
    TAIL,
    check_a_one_channel_frame_is_copied,
    check_second_frame_matches_host,
};
use crate::motion::tests::gpu::{MotionParityCase, UNWRITTEN, hashed_values};
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::upload;

/// The threads of one CubeCL workgroup, as the front launches it.
const CUBECL_THREADS: u32 = 256;

/// The frame plane of [PIXELS] pixels after its [TAIL] sentinels, run on rust-gpu.
fn frame_plane_on_rust_gpu(frames: &[f32], offset: usize, channels: u32) -> Vec<f32> {
    let client = test_gpu_client();
    let sentinels = vec![SENTINEL; PIXELS + TAIL];

    rust_gpu_frame_plane(&client, frames, &sentinels, offset as u32, channels)
}

/// Runs the frame plane of the frame `offset` values into `frames` over `initial`.
fn rust_gpu_frame_plane(
    client: &GpuClient,
    frames: &[f32],
    initial: &[f32],
    offset: u32,
    channels: u32,
) -> Vec<f32> {
    let frames = client.upload_read_only(frames).expect("upload the frames");
    let plane = client.upload(initial).expect("upload the plane");
    let pixels = (initial.len() - TAIL) as u32;

    let queued = run_frame_plane(client, &frames, &plane, offset, pixels, channels);
    queued.expect("the frame plane queues");

    client.read(&plane).expect("read the plane")
}

fn cubecl_frame_plane(
    client: &Client,
    frames: &[f32],
    initial: &[f32],
    offset: u32,
    channels: u32,
) -> Vec<f32> {
    let pixels = (initial.len() - TAIL) as u32;
    let frame_handle = upload(client, frames);
    let plane = upload(client, initial);
    let groups = pixels.div_ceil(CUBECL_THREADS);
    let cubes = CubeCount::new_1d(groups);
    let dim = CubeDim::new_1d(CUBECL_THREADS);

    unsafe {
        let frame_arg = BufferArg::from_raw_parts(frame_handle, frames.len());
        let plane_arg = BufferArg::from_raw_parts(plane.clone(), initial.len());

        pass_frame_plane::launch_unchecked(
            client, cubes, dim, frame_arg, plane_arg, offset, pixels, channels,
        );
    }

    read_cubecl(client, plane)
}

#[test]
fn frame_plane_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();

    for case in MotionParityCase::all() {
        let frame_values = case.pixels() * case.channels as usize;
        let frames = hashed_values(2 * frame_values, 0x91c);
        let initial = vec![UNWRITTEN; case.pixels() + TAIL];
        let offset = frame_values as u32;

        let expected = cubecl_frame_plane(&cubecl, &frames, &initial, offset, case.channels);
        let got = rust_gpu_frame_plane(&gpu, &frames, &initial, offset, case.channels);

        let label = case.label();
        assert_sum_parity(gpu.api(), &label, &expected, &got);
    }
}

#[test]
fn a_one_channel_frame_is_copied_on_rust_gpu() {
    check_a_one_channel_frame_is_copied(frame_plane_on_rust_gpu);
}

#[test]
fn a_one_channel_plane_matches_host_on_rust_gpu() {
    check_second_frame_matches_host(frame_plane_on_rust_gpu, 1);
}

#[test]
fn a_two_channel_plane_matches_host_on_rust_gpu() {
    check_second_frame_matches_host(frame_plane_on_rust_gpu, 2);
}

#[test]
fn a_three_channel_frame_is_refused_on_rust_gpu() {
    let client = test_gpu_client();
    let frames = client
        .upload_read_only(&[0.0_f32; 12])
        .expect("upload the frames");
    let plane = client.upload(&[0.0_f32; 4]).expect("upload the plane");

    let queued = run_frame_plane(&client, &frames, &plane, 0, 4, 3);

    assert!(
        matches!(queued, Err(GpuError::ChannelCount { channels: 3, .. })),
        "three channels queued"
    );
}
