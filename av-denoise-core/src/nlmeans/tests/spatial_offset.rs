use super::helpers::*;
use crate::bench_api::HostIo;
use crate::nlmeans::*;
use crate::options::*;
use crate::testing::signals::correlated_noisy_frame;

/// Spatial-only parameters with a fixed sigma, so the noise offset is nonzero and steady.
///
/// A fixed sigma also keeps automatic estimation off, so only the test touches the correlation state.
fn attenuation_params(sigma: f32) -> NlmParams {
    NlmParams {
        temporal_radius: 0,
        search_radius: 4,
        patch_radius: 3,
        strength: 1.2,
        self_weight: 1.0,
        channels: ChannelMode::Luma,
        prefilter: PrefilterMode::None,
        hq: Some(HqParams {
            auto_strength: false,
            noise_floor: true,
            sigma_override: Some(sigma),
            temporal_confidence: false,
            sigma_scale: 1.0,
        }),
    }
}

/// Sets the spatial table's rho directly, as a fold would after a temporal sample.
#[test]
fn rho_attenuation_changes_spatial_weighting_on_correlated_content() {
    let client = make_client();
    let width = 48;
    let height = 48;
    let sigma_marginal = 20.0 / 255.0;
    let sigma_pre = sigma_marginal / 0.375f32.sqrt();

    let frame = correlated_noisy_frame(width, height, 0.5, sigma_pre, 7);
    let params = attenuation_params(sigma_marginal);

    let mut rho_zero = NlmDenoiser::new(&client, params.clone(), width, height).expect("build denoiser");
    rho_zero.push_frame(&frame);
    let rho_zero_out = rho_zero.denoise().unwrap().unwrap();

    let mut rho_high = NlmDenoiser::new(&client, params, width, height).expect("build denoiser");
    rho_high.front.noise.set_fixed_rho_for_test(0.65);
    rho_high.push_frame(&frame);
    let rho_high_out = rho_high.denoise().unwrap().unwrap();

    let mut max_diff = 0.0f32;
    let pairs = rho_zero_out.iter().zip(rho_high_out.iter()).enumerate();
    for (i, (&zero_value, &high_value)) in pairs {
        assert!(
            zero_value.is_finite() && high_value.is_finite(),
            "pixel {i}: non-finite output"
        );
        assert!(
            (0.0..=1.0).contains(&zero_value),
            "pixel {i}: rho=0 output out of range: {zero_value}"
        );
        assert!(
            (0.0..=1.0).contains(&high_value),
            "pixel {i}: rho=0.65 output out of range: {high_value}"
        );
        max_diff = max_diff.max((zero_value - high_value).abs());
    }

    assert!(
        max_diff > 1e-4,
        "expected rho attenuation to change the spatial weighting somewhere, max diff was {max_diff}"
    );
}
