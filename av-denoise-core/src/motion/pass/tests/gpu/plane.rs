use crate::gpu::{GpuClient, GpuError};
use crate::motion::gpu::pass::plane::run_frame_plane;
use crate::motion::pass::tests::plane::{
    PIXELS,
    SENTINEL,
    TAIL,
    check_a_one_channel_frame_is_copied,
    check_second_frame_matches_host,
};
use crate::testing::test_gpu_client;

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
