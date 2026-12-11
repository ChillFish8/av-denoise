use crate::collab::kernels::fused::grid::{grid_fwd_host, grid_inv_host};
use crate::collab::{MAX_TEMPORAL_RADIUS, grid_frames};

#[test]
fn host_grid_inverse_undoes_the_host_forward() {
    let input = [0.7f32, -1.3, 0.2, 2.5, 0.05, -3.0, 1.1, 0.4];

    for grid_frames in [2u32, 4] {
        let forward = grid_fwd_host(&input, grid_frames);
        let round_trip = grid_inv_host(&forward, grid_frames);

        for m in 0..8 {
            assert!((input[m] - round_trip[m]).abs() < 1e-5, "T={grid_frames} m={m}");
        }
    }
}

/// Coefficient `s * T + t` with `t > 0` is temporal detail after both passes.
#[test]
fn a_volume_constant_in_time_has_no_temporal_detail() {
    for grid_frames in [2u32, 4] {
        let volumes = 8 / grid_frames;
        let mut input = [0.0f32; 8];
        for volume in 0..volumes {
            for frame in 0..grid_frames {
                input[(volume * grid_frames + frame) as usize] = 0.3 + volume as f32 * 0.25;
            }
        }

        let output = grid_fwd_host(&input, grid_frames);

        for volume in 0..volumes {
            for frame in 1..grid_frames {
                let index = (volume * grid_frames + frame) as usize;
                assert!(
                    output[index].abs() < 1e-6,
                    "T={grid_frames} coefficient {index} should be zero, got {}",
                    output[index]
                );
            }
        }
    }
}

#[test]
fn grid_frames_follows_the_temporal_radius() {
    assert_eq!(grid_frames(1), 2);
    assert_eq!(grid_frames(2), 4);
    assert_eq!(grid_frames(MAX_TEMPORAL_RADIUS), 4);
}
