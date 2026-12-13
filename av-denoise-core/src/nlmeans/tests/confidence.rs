use super::helpers::*;
use crate::bench_api::HostIo;
use crate::nlmeans::*;
use crate::options::*;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;

fn params(hq: Option<HqParams>) -> NlmParams {
    NlmParams {
        temporal_radius: 1,
        search_radius: 2,
        patch_radius: 2,
        strength: 1.2,
        self_weight: 1.0,
        channels: ChannelMode::Luma,
        prefilter: PrefilterMode::None,
        hq,
    }
}

fn pinned_hq(temporal_confidence: bool) -> Option<HqParams> {
    let hq = HqParams {
        temporal_confidence,
        ..HqParams::with_sigma(4.0 / 255.0)
    };

    Some(hq)
}

/// Pushes three flat frames and denoises the window they fill.
fn denoised(params: NlmParams) -> NlmDenoiser {
    let client = make_client();
    let frame = make_uniform_frame(WIDTH, HEIGHT, 1, 0.5);
    let mut denoiser = NlmDenoiser::new(&client, params, WIDTH, HEIGHT).expect("build denoiser");

    for _ in 0..3 {
        denoiser.push_frame(&frame);
    }

    denoiser.denoise().expect("denoise failed");
    denoiser
}

#[test]
fn the_pass_fills_the_window_confidence() {
    let hq = pinned_hq(true);
    let pass_params = params(hq);
    let denoiser = denoised(pass_params);

    assert!(denoiser.weighs_confidence());

    let grid = denoiser.grouping_ctx();
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let stride = grid.conf_stride() as usize;
    let fields = denoiser
        .front
        .window_fields
        .as_ref()
        .expect("the window gathers its fields");
    let data: Vec<f32> = denoiser
        .client()
        .read(&fields.confidence)
        .expect("confidence readback failed");

    for neighbour in 0..2 {
        let start = neighbour * stride;
        let values = &data[start..start + blocks];
        for (block, &value) in values.iter().enumerate() {
            assert!(
                (0.0..=1.0).contains(&value),
                "neighbour {neighbour} block {block}: confidence {value}"
            );
        }
    }
}

#[test]
fn hq_confidence_is_live_at_defaults() {
    let client = make_client();
    let options = NlmeansHqOptions {
        nlm: NlmeansOptions {
            mode: DenoisingMode::Temporal { radius: 2 },
            ..NlmeansOptions::default()
        },
        hq: HqParams::default(),
    };
    let algorithm = NlmeansAlgorithm::Hq(options);
    let hq_params = resolve_params(&algorithm, ChannelMode::Luma);
    let denoiser = NlmDenoiser::new(&client, hq_params, WIDTH, HEIGHT).expect("build denoiser");

    assert!(denoiser.weighs_confidence());
}

#[test]
fn the_fast_path_gathers_no_confidence() {
    let fast_params = params(None);
    let denoiser = denoised(fast_params);

    assert!(!denoiser.weighs_confidence());
    assert!(denoiser.front.window_fields.is_none());
}

#[test]
fn confidence_is_off_on_the_pass_when_temporal_confidence_is_disabled() {
    let hq = pinned_hq(false);
    let pass_params = params(hq);
    let denoiser = denoised(pass_params);

    assert!(!denoiser.weighs_confidence());
}
