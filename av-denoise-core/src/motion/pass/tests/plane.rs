use crate::gpu::{GpuClient, GpuError};
use crate::motion::pass::plane::run_frame_plane;
use crate::testing::test_gpu_client;

/// Pixels per frame, not a multiple of the launch's workgroup size so the tail runs.
pub(super) const PIXELS: usize = 301;
/// Values past the plane, which the kernel never writes.
pub(super) const TAIL: usize = 3;
/// The value every plane word starts at, so a word the kernel skips or overruns shows.
pub(super) const SENTINEL: f32 = -9.0;

/// Averages the frame `offset` values into `frames`, of `channels` values per pixel, into a plane
/// of [PIXELS] values followed by [TAIL] sentinels.
pub(super) type FramePlaneRunner = fn(&[f32], usize, u32) -> Vec<f32>;

/// The mean of each pixel's `channels` values, from the frame `offset` values into `frames`.
fn frame_plane_host(frames: &[f32], offset: usize, channels: usize) -> Vec<f32> {
    (0..PIXELS)
        .map(|pixel| {
            let first = offset + pixel * channels;
            let values = &frames[first..first + channels];
            let total: f32 = values.iter().sum();

            total / channels as f32
        })
        .collect()
}

/// Two frames of `channels` values per pixel, each value distinct.
fn two_frames(channels: usize) -> Vec<f32> {
    let len = 2 * PIXELS * channels;

    (0..len)
        .map(|index| {
            let hashed = (index as u32).wrapping_mul(2_654_435_761);
            hashed as f32 / u32::MAX as f32
        })
        .collect()
}

pub(super) fn check_second_frame_matches_host(run: FramePlaneRunner, channels: u32) {
    let frames = two_frames(channels as usize);
    let offset = PIXELS * channels as usize;

    let gpu = run(&frames, offset, channels);
    let host = frame_plane_host(&frames, offset, channels as usize);

    for (pixel, (actual, expected)) in gpu.iter().zip(&host).enumerate() {
        let difference = (actual - expected).abs();
        assert!(
            difference <= 1e-6,
            "{channels} channels, pixel {pixel}: {actual} vs {expected}"
        );
    }

    assert_eq!(&gpu[PIXELS..], &[SENTINEL; TAIL]);
}

pub(super) fn check_a_one_channel_frame_is_copied(run: FramePlaneRunner) {
    let frames = two_frames(1);

    let gpu = run(&frames, PIXELS, 1);

    assert_eq!(&gpu[..PIXELS], &frames[PIXELS..]);
}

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
