use super::search::{SearchCase, assert_search_tie_bound, run_search_mode};
use crate::collab::constants::{
    Centre,
    CollabVariant,
    GROUP_USES_GRID,
    MEMBER_WORDS,
    grid_fwd_host,
    grid_inv_host,
};
use crate::collab::{MAX_K, MAX_TEMPORAL_RADIUS, grid_frames};
use crate::gpu::parity::assert_bits_eq;
use crate::testing::test_gpu_client;
use crate::tune::sites::SearchVariant;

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

#[test]
fn sliding_box_wide_temporal_grid_matches_global_search_with_occlusions() {
    let gpu = test_gpu_client();
    let supports_f16 = gpu.properties().supports_f16;
    let modes: &[bool] = if supports_f16 { &[false, true] } else { &[false] };
    let sliding_box = SearchVariant(CollabVariant {
        centre: Centre::SlidingBox,
        ..CollabVariant::BASELINE
    });
    let sliding_box_wide = SearchVariant(CollabVariant {
        centre: Centre::SlidingBoxWide,
        ..CollabVariant::BASELINE
    });

    // 192x128 at spatial_radius = 9 ensures interior 15x7 workgroups (bx = 1, by = 1..=2) execute.
    let (width, height) = (192_u32, 128_u32);
    let radius = 2_u32;
    let spatial_radius = 9_u32;

    for &f16_search in modes {
        for channels in [1_u32, 2] {
            if channels == 2 && !f16_search {
                continue;
            }

            for grid_len in [2_u32, 4] {
                let mut case = SearchCase::synthetic(width, height, channels, radius, spatial_radius, false);
                case.grid_frames = grid_len;

                // Create a valid motion region and a partial occlusion band inside the interior workgroups.
                let neighbours = 2 * radius;
                for t in 0..neighbours {
                    for by in 0..case.blocks_y {
                        for bx in 0..case.blocks_x {
                            let block = by * case.blocks_x + bx;
                            let conf_idx = (t * case.conf_stride + block) as usize;
                            let in_occlusion_band = (6..10).contains(&by);
                            case.confidence[conf_idx] = if in_occlusion_band { 0.01 } else { 0.95 };
                        }
                    }
                }

                let expected = run_search_mode(&gpu, &case, sliding_box, f16_search);
                let got = run_search_mode(&gpu, &case, sliding_box_wide, f16_search);
                let label = format!("c{channels}_f16={f16_search}_grid={grid_len}");
                if f16_search {
                    assert_search_tie_bound(&label, &case, true, &expected, &got);
                } else {
                    assert_bits_eq(&label, &expected, &got);
                }

                let mut filled = 0_usize;
                let mut unfilled = 0_usize;
                for group in got.chunks(MEMBER_WORDS as usize) {
                    if (group[MAX_K as usize] & GROUP_USES_GRID) != 0 {
                        filled += 1;
                    } else {
                        unfilled += 1;
                    }
                }

                assert!(filled > 0, "{label}: expected some filled temporal grids");
                assert!(unfilled > 0, "{label}: expected some occluded unfilled grids");
            }
        }
    }
}
