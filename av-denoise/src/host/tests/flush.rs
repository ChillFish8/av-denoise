use std::collections::VecDeque;
use std::thread;
use std::time::Duration;

use av_denoise_core::{ChromaLayout, DenoisingMode};

use crate::host::{ChannelIntent, DenoiserOptions, HostDenoiser};

fn create_temporal_luma_denoiser() -> HostDenoiser {
    let options = DenoiserOptions::builder()
        .intent(ChannelIntent::Luma)
        .chroma(ChromaLayout::Gray)
        .mode(DenoisingMode::Temporal { radius: 1 })
        .build();
    let accelerator = crate::testing::test_accelerator();
    let device = crate::testing::test_device();
    HostDenoiser::create(&[accelerator], &device, 16, 16, options).expect("denoiser construction failed")
}

#[test]
fn flush_into_reuses_plane_capacities_and_excludes_sink_time_from_submit() {
    let frame_count = 3_usize;
    let plane_bytes = 16 * 16;
    let frames: Vec<Vec<u8>> = (0..frame_count)
        .map(|idx| vec![40_u8.wrapping_add(idx as u8 * 30); plane_bytes])
        .collect();

    let mut reference = create_temporal_luma_denoiser();
    for frame in &frames {
        reference.push(&[frame]).expect("reference push");
    }
    let mut expected = Vec::new();
    reference
        .flush(|planes| expected.push(planes))
        .expect("reference flush");
    assert_eq!(expected.len(), frame_count);

    let mut denoiser = create_temporal_luma_denoiser();
    for frame in &frames {
        denoiser.push(&[frame]).expect("push");
    }

    let mut pool: VecDeque<Vec<Vec<u8>>> = (0..frame_count)
        .map(|_| vec![Vec::with_capacity(plane_bytes)])
        .collect();
    let expected_ptrs: Vec<*const u8> = pool.iter().map(|bufs| bufs[0].as_ptr()).collect();

    let sleep_per_frame = Duration::from_millis(25);
    let total_sleep = sleep_per_frame * frame_count as u32;
    let mut actual = Vec::new();
    let mut actual_ptrs = Vec::new();

    denoiser
        .flush_into(
            || pool.pop_front().expect("pool has preallocated buffer"),
            |planes| {
                actual_ptrs.push(planes[0].as_ptr());
                actual.push(planes);
                thread::sleep(sleep_per_frame);
            },
        )
        .expect("flush_into");

    assert_eq!(actual.len(), frame_count);
    assert_eq!(actual, expected, "flush_into pixels must match flush exactly");
    assert_eq!(
        actual_ptrs, expected_ptrs,
        "flush_into must reuse pre-allocated plane pointers without reallocation"
    );

    let timing = denoiser.timing();
    assert!(
        timing.submit < total_sleep,
        "flush_into must exclude sink time from submit: submit={:?}, total_sleep={:?}",
        timing.submit,
        total_sleep
    );
}
