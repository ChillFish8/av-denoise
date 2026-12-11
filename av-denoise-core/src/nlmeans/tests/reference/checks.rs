use super::{
    NLM_PARITY_SIZES,
    host_channel_scale,
    host_clamp_coord,
    host_read_clamped,
    host_scaled_distance,
    host_welsch_weight,
    noisy_ring,
};
use crate::nlmeans::gpu::NlmGeometry;
use crate::tune::SiteCandidate;
use crate::tune::sites::WindowCandidate;

#[test]
fn smallest_parity_size_fits_inside_every_block() {
    let [.., (width, height)] = NLM_PARITY_SIZES;

    for candidate in WindowCandidate::ALL {
        let (block_x, block_y) = candidate.block();
        assert!(width < block_x && height < block_y, "{candidate:?}");
    }
}

#[test]
fn host_clamp_coord_clamps_to_the_edges() {
    assert_eq!(host_clamp_coord(-3, 7), 0);
    assert_eq!(host_clamp_coord(0, 7), 0);
    assert_eq!(host_clamp_coord(4, 7), 4);
    assert_eq!(host_clamp_coord(6, 7), 6);
    assert_eq!(host_clamp_coord(9, 7), 6);
}

#[test]
fn host_read_clamped_reads_the_nearest_edge_pixel() {
    let geometry = NlmGeometry {
        width: 3,
        height: 2,
        channels: 2,
    };
    let frames: Vec<f32> = (0..24).map(|value| value as f32).collect();

    assert_eq!(host_read_clamped(&frames, geometry, 1, 0, 0), [2.0, 3.0]);
    assert_eq!(host_read_clamped(&frames, geometry, -4, 5, 1), [18.0, 19.0]);
    assert_eq!(host_read_clamped(&frames, geometry, 8, -1, 1), [16.0, 17.0]);
}

#[test]
fn host_read_clamped_leaves_the_chroma_lane_zero_on_luma() {
    let geometry = NlmGeometry {
        width: 2,
        height: 2,
        channels: 1,
    };
    let frames = [0.25, 0.5, 0.75, 1.0];

    assert_eq!(host_read_clamped(&frames, geometry, 1, 1, 0), [1.0, 0.0]);
}

/// The second lane's square rounds away unless the first lane's square is fused into it.
#[test]
fn host_scaled_distance_follows_the_shader_shape() {
    let small = 2.0_f32.powi(-12);
    let large = 1.0 + small;
    let fused = 1.0 + 2.0_f32.powi(-11) + 2.0_f32.powi(-23);
    let plain_sum = large * large + small * small;

    let chroma = host_scaled_distance([large, small], 2);
    let luma = host_scaled_distance([large, 7.0], 1);

    assert_ne!(fused, plain_sum);
    assert_eq!(chroma, fused * 1.5);
    assert_ne!(chroma, plain_sum * 1.5);
    assert_eq!(luma, large * (large * 3.0));
}

#[test]
fn host_channel_scale_gives_every_pixel_the_same_weight() {
    for channels in [1, 2] {
        let scale = host_channel_scale(channels);
        let pixel_scale = scale * channels as f32;
        assert_eq!(pixel_scale, 3.0, "{channels} channels");
    }
}

#[test]
fn host_welsch_weight_is_one_within_the_noise_offset() {
    assert_eq!(host_welsch_weight(0.5, 4.0, 0.75), 1.0);
}

#[test]
fn host_welsch_weight_decays_past_the_noise_offset() {
    let weight = host_welsch_weight(1.0, 2.0, 0.5);
    let inverse_e = f32::from_bits(0x3EBC_5AB2);

    assert_eq!(weight, inverse_e);
}

#[test]
fn noisy_ring_repeats_for_a_seed() {
    let first = noisy_ring(17, 9, 2, 3, 11);
    let second = noisy_ring(17, 9, 2, 3, 11);
    let other = noisy_ring(17, 9, 2, 3, 12);

    assert_eq!(first.len(), 17 * 9 * 2 * 3);
    assert_eq!(first, second);
    assert_ne!(first, other);
}

#[test]
fn noisy_ring_stays_between_0_and_1() {
    let ring = noisy_ring(33, 17, 1, 2, 5);
    let in_range = ring.iter().all(|sample| (0.0..=1.0).contains(sample));

    assert!(in_range);
}
