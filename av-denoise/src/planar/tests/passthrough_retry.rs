use super::*;
use crate::{Algorithm, DenoisingMode};

/// Chroma-only intent, so luma is the uncleaned plane and chroma is the group that can report
/// `QueueFull`.
fn chroma_only_options() -> PlaneOptions {
    PlaneOptions {
        accelerators: vec![crate::testing::test_accelerator()],
        device: crate::testing::test_device(),
        intent: ChannelIntent::Chroma,
        mode: DenoisingMode::Spacial,
        algorithm: Algorithm::default(),
        luma_strength: None,
        chroma_strength: None,
        luma_lambda_ht: None,
        chroma_lambda_ht: None,
        luma_sigma_scale: None,
        chroma_sigma_scale: None,
        luma_lambda_ht_scale: None,
        chroma_lambda_ht_scale: None,
        luma_wiener: None,
        chroma_wiener: None,
        luma_stabilize: None,
        chroma_stabilize: None,
        luma_stabilize_smoothing: None,
        chroma_stabilize_smoothing: None,
        tuning: TuningMode::Off,
        deterministic: false,
    }
}

/// A frame whose uniform luma plane carries `marker`, so the frame an output came from shows.
fn marked_planes(layout: FrameLayout, marker: u16) -> Planes {
    let luma_pixels = layout.luma_pixels();

    Planes {
        y: fill_plane(luma_pixels, marker, layout.depth),
        u: layout.neutral_chroma_plane(),
        v: layout.neutral_chroma_plane(),
    }
}

#[test]
fn queue_full_retry_does_not_repeat_the_passthrough_plane() {
    let layout = FrameLayout {
        width: 16,
        height: 16,
        subsampling: Subsampling::Yuv420,
        depth: Depth::Eight,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    };
    let options = chroma_only_options();
    let mut denoiser = PlanarDenoiser::create(&options, layout).expect("denoiser construction failed");
    let mut outputs = Vec::new();

    // Spatial mode runs a depth-MAX_PENDING pipeline, so the first MAX_PENDING pushes land directly.
    let count = crate::MAX_PENDING + 1;
    let sources: Vec<_> = (0..count)
        .map(|index| marked_planes(layout, 10 + index as u16))
        .collect();
    for source in &sources[..crate::MAX_PENDING] {
        denoiser.push(source).expect("initial push should land");
    }

    // The next push hits QueueFull.
    let overflow = &sources[crate::MAX_PENDING];
    let err = denoiser.push(overflow).expect_err("expected QueueFull");
    assert!(
        matches!(err, DenoiserError::QueueFull),
        "expected QueueFull, got {err:?}"
    );

    // Drain one output, then retry the whole push for the same frame.
    let received = denoiser.recv().expect("recv after drain failed");
    outputs.extend(received);
    denoiser
        .push(overflow)
        .expect("retry push should land after drain");
    denoiser
        .flush(|planes| outputs.push(planes))
        .expect("flush failed");

    // Every accepted frame comes out once, each with its own luma plane and none repeated.
    let expected_markers: Vec<u8> = (0..count).map(|index| 10 + index as u8).collect();
    let markers: Vec<u8> = outputs.iter().map(|planes| planes.y[0]).collect();
    assert_eq!(markers, expected_markers);

    for (planes, source) in outputs.iter().zip(&sources) {
        assert_eq!(planes.y, source.y, "luma should pass through unchanged");
    }
}
