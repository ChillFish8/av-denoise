use super::helpers::*;
use crate::bench_api::HostIo;
use crate::nlmeans::params::sigma_eff;
use crate::nlmeans::*;
use crate::noise::tests::fold_reference::relative_gap;
use crate::noise::tests::frames::MAX_RELATIVE;
use crate::noise::{NOISE_CHANNELS, NoiseSnapshot};
use crate::options::*;

fn snapshot(denoiser: &NlmDenoiser) -> NoiseSnapshot {
    denoiser.noise_snapshot().expect("the noise state reads back")
}

/// The first channel of a chain, `None` before the chain's first update.
fn first_channel(chain: Option<[f32; NOISE_CHANNELS as usize]>) -> Option<f32> {
    chain.map(|sigmas| sigmas[0])
}

/// HQ auto-estimation params at k=0.
///
/// The temporal chain needs `temporal_radius >= 1`, so at k=0 only the two spatial statistics (frame
/// mean and block p25) can tell the median and low chains apart.
fn auto_params_k0() -> NlmParams {
    NlmParams {
        temporal_radius: 0,
        search_radius: 3,
        patch_radius: 2,
        strength: 1.2,
        self_weight: 1.0,
        channels: ChannelMode::Luma,
        prefilter: PrefilterMode::None,
        hq: Some(HqParams {
            auto_strength: true,
            noise_floor: true,
            sigma_override: None,
            temporal_confidence: false,
            sigma_scale: 1.0,
        }),
    }
}

/// [auto_params_k0] on the chroma planes, whose derived values follow the median and low chains.
///
/// A luma front takes its derived values from the scene reading instead.
fn chroma_params_k0() -> NlmParams {
    NlmParams {
        channels: ChannelMode::Chroma,
        ..auto_params_k0()
    }
}

/// The channels of a [chroma_params_k0] frame.
const CHROMA_CHANNELS: u32 = 2;

/// A chroma frame whose top half carries `sigma_a` noise and whose bottom half carries `sigma_b`,
/// both at the same base level.
fn block_heterogeneous_frame(width: u32, height: u32, base: f32, sigma_a: f32, sigma_b: f32) -> Vec<f32> {
    let top = make_noisy_gaussian_frame(width, height, CHROMA_CHANNELS, base, &[sigma_a]);
    let bottom = make_noisy_gaussian_frame(width, height, CHROMA_CHANNELS, base, &[sigma_b]);
    let row_len = (width * CHROMA_CHANNELS) as usize;
    let half = (height / 2) as usize;
    let mut frame = top;
    for row in half..height as usize {
        let start = row * row_len;
        frame[start..start + row_len].copy_from_slice(&bottom[start..start + row_len]);
    }

    frame
}

/// Uniform chroma noise puts the block p25 close to the frame mean, so the low chain stays close to the
/// median chain and `noise_offset` close to the median-based offset.
#[test]
fn uniform_noise_low_chain_matches_median_chain() {
    let client = make_client();
    let width = 256;
    let height = 256;
    let sigma = 8.0 / 255.0;
    let frame = make_noisy_gaussian_frame(width, height, CHROMA_CHANNELS, 0.5, &[sigma]);

    let params = chroma_params_k0();
    let mut denoiser = NlmDenoiser::new(&client, params, width, height).expect("build denoiser");
    denoiser.push_frame(&frame);
    // The flush runs the pass the noise look-ahead holds back, and leaves its fold in place.
    denoiser.flush(|_| {}).unwrap();

    let folded = snapshot(&denoiser);
    let medians = folded.median.expect("the flush pass folds");
    let median = medians[0];
    let low = first_channel(folded.low).expect("the flush pass folds");
    let noise_offset = folded.derived.noise_offset;
    let chroma_medians = &medians[..CHROMA_CHANNELS as usize];

    let relative_error = (low - median).abs() / median;
    assert!(
        relative_error <= 0.15,
        "uniform noise: low chain {low} should sit close to median chain {median} (rel err {relative_error:.3})"
    );

    let expected_offset = denoiser.params.noise_offset_with(Some(chroma_medians));
    let offset_relative_error = (noise_offset - expected_offset).abs() / expected_offset;
    assert!(
        offset_relative_error <= 0.3,
        "uniform noise: noise_offset {noise_offset} should stay close to the pre-split median-based offset \
         {expected_offset} (rel err {offset_relative_error:.3})"
    );
}

/// Half the chroma frame sits at a low sigma and half at a much higher one, so the low chain reads below
/// the median chain.
#[test]
fn split_noise_offset_tracks_low_chain_strength_tracks_median() {
    let client = make_client();
    let width = 256;
    let height = 256;
    let sigma_a = 2.0 / 255.0;
    let sigma_b = 20.0 / 255.0;
    let frame = block_heterogeneous_frame(width, height, 0.5, sigma_a, sigma_b);

    let params = chroma_params_k0();
    let mut denoiser = NlmDenoiser::new(&client, params, width, height).expect("build denoiser");
    denoiser.push_frame(&frame);
    // The flush runs the pass the noise look-ahead holds back, and leaves its fold in place.
    denoiser.flush(|_| {}).unwrap();

    let folded = snapshot(&denoiser);
    let medians = folded.median.expect("the flush pass folds");
    let median = medians[0];
    let low = first_channel(folded.low).expect("the flush pass folds");
    let noise_offset = folded.derived.noise_offset;
    let h2_inv_norm = folded.derived.h2_inv_norm;
    let chroma_medians = &medians[..CHROMA_CHANNELS as usize];

    assert!(
        low < median,
        "block-heterogeneous noise: low chain {low} should read below median chain {median}"
    );

    let expected_median_offset = denoiser.params.noise_offset_with(Some(chroma_medians));
    assert!(
        noise_offset < expected_median_offset,
        "noise_offset {noise_offset} should track the low chain strictly below the median-based offset {expected_median_offset}"
    );

    // The fold scales a host coefficient by the folded sigma, so it matches the host formula to
    // within rounding rather than bit for bit.
    let effective_sigma = sigma_eff(chroma_medians, ChannelMode::Chroma);
    let expected_h2 = denoiser.params.h2_inv_norm_with(Some(effective_sigma));
    let h2_gap = relative_gap(h2_inv_norm, expected_h2);
    assert!(
        h2_gap <= MAX_RELATIVE,
        "h2_inv_norm {h2_inv_norm} must keep tracking the median chain's {expected_h2}, {h2_gap:e} apart"
    );
}
