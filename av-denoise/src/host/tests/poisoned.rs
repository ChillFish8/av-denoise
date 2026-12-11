use av_denoise_core::{ChromaLayout, DenoisingMode};

use crate::host::{ChannelIntent, DenoiserError, DenoiserOptions, HostDenoiser};

#[test]
fn a_poisoned_denoiser_refuses_work_until_reset() {
    let accelerators = [crate::testing::test_accelerator()];
    let device = crate::testing::test_device();
    let options = DenoiserOptions::builder()
        .intent(ChannelIntent::Luma)
        .chroma(ChromaLayout::Gray)
        .mode(DenoisingMode::Spacial)
        .build();
    let mut denoiser =
        HostDenoiser::create(&accelerators, &device, 32, 32, options).expect("denoiser builds");
    let frame = vec![128u8; 32 * 32];

    denoiser.poison_for_test();

    let pushed = denoiser.push(&[&frame]);
    assert!(matches!(pushed, Err(DenoiserError::Poisoned)));

    let received = denoiser.recv();
    assert!(matches!(received, Err(DenoiserError::Poisoned)));

    denoiser.reset_stream();

    denoiser.push(&[&frame]).expect("push succeeds after reset");
    let output = denoiser
        .recv()
        .expect("recv succeeds after reset")
        .expect("spatial frame is ready");
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].len(), 32 * 32);
}
