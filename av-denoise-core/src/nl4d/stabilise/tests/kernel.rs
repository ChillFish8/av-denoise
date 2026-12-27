use super::reference::{cpu_stabilise_fir, run_fir_gpu, synthetic_fir_ring};
use crate::engine::align::StorageAlign;
use crate::gpu::{GpuError, WORD_BYTES};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::stabilise::kernels::{
    MAX_NEIGHBOURS,
    StabiliseFirBindings,
    StabiliseFirGeometry,
    launch_stabilise_fir,
};
use crate::nl4d::stabilise::{StabilizeSmoothing, StabilizeStrength};
use crate::testing::test_gpu_client;

fn build_mixed_fields(
    blocks_x: u32,
    blocks_y: u32,
    neighbours: u32,
    mv_stride: u32,
    conf_stride: u32,
) -> (Vec<f32>, Vec<f32>) {
    let blocks = (blocks_x * blocks_y) as usize;
    let mut subpixel_mv = vec![0.0_f32; neighbours as usize * mv_stride as usize];
    let mut confidence = vec![0.0_f32; neighbours as usize * conf_stride as usize];

    for nb_k in 0..neighbours as usize {
        let mv_base = nb_k * mv_stride as usize;
        let conf_base = nb_k * conf_stride as usize;
        let sign = if nb_k % 2 == 0 { 1.0_f32 } else { -1.0_f32 };

        for block_idx in 0..blocks {
            let tweak = ((block_idx % 5) as f32 - 2.0) * 0.125;
            subpixel_mv[mv_base + block_idx * 2] = sign * (0.35 + tweak);
            subpixel_mv[mv_base + block_idx * 2 + 1] = -sign * (0.25 + tweak * 0.5);
            confidence[conf_base + block_idx] = match (block_idx + nb_k) % 6 {
                0 => -1.0,
                1 => -0.5,
                2 => 0.15,
                3 => 0.45,
                4 => 0.75,
                _ => 0.95,
            };
        }
    }

    (subpixel_mv, confidence)
}

#[test]
fn gpu_matches_cpu_reference_on_odd_dims_and_partial_edge_tiles() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let preset = StabilizeStrength::MEDIUM.preset();
    let sigma_est = 2.0 / 255.0;

    for (width, height) in [(37_u32, 29_u32), (65_u32, 51_u32)] {
        let grid = fine_motion_ctx(width, height, 0, align);
        let neighbours = 4_u32;
        let ring_frames = 5_u32;
        let mv_stride = grid.mv_stride();
        let conf_stride = grid.conf_stride();

        let (subpixel_mv, confidence) =
            build_mixed_fields(grid.blocks_x, grid.blocks_y, neighbours, mv_stride, conf_stride);
        let neighbour_slots = [0_u32, 1, 3, 4];

        for channels in [1_u32, 2_u32] {
            let geom = StabiliseFirGeometry {
                width,
                height,
                channels,
                blocks_x: grid.blocks_x,
                blocks_y: grid.blocks_y,
                neighbours,
                mv_stride,
                conf_stride,
                ring_frames,
            };
            let mut frames = synthetic_fir_ring(width, height, channels, ring_frames);
            // Add a per-neighbour tile brightness shift so C0 fade reduction runs on partial edge tiles.
            let frame_elems = (width * height * channels) as usize;
            for (slot, shift) in [
                (0_usize, -3.0 / 255.0),
                (1, -2.5 / 255.0),
                (3, 2.5 / 255.0),
                (4, 3.0 / 255.0),
            ] {
                let start = slot * frame_elems;
                for sample in &mut frames[start..start + frame_elems] {
                    *sample = (*sample + shift).clamp(0.0, 1.0);
                }
            }

            let expected = cpu_stabilise_fir(
                &geom,
                preset,
                StabilizeSmoothing::OFF,
                sigma_est,
                2,
                &frames,
                &subpixel_mv,
                &confidence,
                &neighbour_slots,
            );
            let actual = run_fir_gpu(
                &client,
                &geom,
                preset,
                StabilizeSmoothing::OFF,
                sigma_est,
                2,
                &frames,
                &subpixel_mv,
                &confidence,
                &neighbour_slots,
            );

            let max_diff = expected
                .iter()
                .zip(actual.iter())
                .map(|(exp, act)| (exp - act).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "{width}x{height} c={channels} FIR odd-dim parity failed: max_abs_diff={max_diff}"
            );
        }
    }
}

#[test]
fn gpu_matches_cpu_reference_across_radii_r1_r2_r4_r8_and_mixed_slots() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 32_u32;
    let height = 24_u32;
    let grid = fine_motion_ctx(width, height, 0, align);
    let mv_stride = grid.mv_stride();
    let conf_stride = grid.conf_stride();

    let strengths = StabilizeStrength::ALL;

    for radius in [1_u32, 2, 4, 8] {
        let neighbours = 2 * radius;
        let ring_frames = 2 * radius + 1;
        let centre_slot = radius;
        let geom = StabiliseFirGeometry {
            width,
            height,
            channels: 1,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            neighbours,
            mv_stride,
            conf_stride,
            ring_frames,
        };
        let frames = synthetic_fir_ring(width, height, 1, ring_frames);
        let (subpixel_mv, confidence) =
            build_mixed_fields(grid.blocks_x, grid.blocks_y, neighbours, mv_stride, conf_stride);

        let full_slots: Vec<u32> = (0..ring_frames).filter(|&slot| slot != centre_slot).collect();
        let mut sparse_slots = full_slots.clone();
        for (idx, slot) in sparse_slots.iter_mut().enumerate() {
            if idx % 3 == 0 {
                *slot = u32::MAX;
            }
        }

        for (strength_idx, strength) in strengths.iter().copied().enumerate() {
            let preset = strength.preset();
            let sigma_est = 1.5 / 255.0;
            let slots = if strength_idx % 2 == 0 {
                &full_slots
            } else {
                &sparse_slots
            };

            let expected = cpu_stabilise_fir(
                &geom,
                preset,
                StabilizeSmoothing::OFF,
                sigma_est,
                centre_slot,
                &frames,
                &subpixel_mv,
                &confidence,
                slots,
            );
            let actual = run_fir_gpu(
                &client,
                &geom,
                preset,
                StabilizeSmoothing::OFF,
                sigma_est,
                centre_slot,
                &frames,
                &subpixel_mv,
                &confidence,
                slots,
            );

            let max_diff = expected
                .iter()
                .zip(actual.iter())
                .map(|(exp, act)| (exp - act).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "R={radius} strength={strength:?} FIR parity failed: max_abs_diff={max_diff}"
            );
        }
    }
}

#[test]
fn all_inactive_neighbour_slots_passthrough_bit_exact() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 32_u32;
    let height = 24_u32;
    let grid = fine_motion_ctx(width, height, 0, align);
    let neighbours = 4_u32;
    let ring_frames = 5_u32;
    let mv_stride = grid.mv_stride();
    let conf_stride = grid.conf_stride();
    let (subpixel_mv, confidence) =
        build_mixed_fields(grid.blocks_x, grid.blocks_y, neighbours, mv_stride, conf_stride);
    let inactive_slots = [u32::MAX; 4];
    let preset = StabilizeStrength::VERY_HIGH.preset();
    let sigma_est = 3.0 / 255.0;

    for channels in [1_u32, 2_u32] {
        let geom = StabiliseFirGeometry {
            width,
            height,
            channels,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            neighbours,
            mv_stride,
            conf_stride,
            ring_frames,
        };
        let frames = synthetic_fir_ring(width, height, channels, ring_frames);
        let centre_slot = 2_u32;
        let frame_elems = (width * height * channels) as usize;
        let centre_expected =
            &frames[centre_slot as usize * frame_elems..(centre_slot as usize + 1) * frame_elems];

        let actual = run_fir_gpu(
            &client,
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            sigma_est,
            centre_slot,
            &frames,
            &subpixel_mv,
            &confidence,
            &inactive_slots,
        );

        for (idx, (&act, &exp)) in actual.iter().zip(centre_expected.iter()).enumerate() {
            assert_eq!(
                act.to_bits(),
                exp.to_bits(),
                "c={channels} inactive passthrough differed at elem {idx}: got {act}, expected {exp}"
            );
        }
    }
}

#[test]
fn integer_fast_path_and_catmull_rom_subpixel_match_cpu() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 32_u32;
    let height = 32_u32;
    let grid = fine_motion_ctx(width, height, 0, align);
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let mv_stride = grid.mv_stride();
    let conf_stride = grid.conf_stride();
    let neighbours = 2_u32;
    let ring_frames = 3_u32;
    let geom = StabiliseFirGeometry {
        width,
        height,
        channels: 1,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        neighbours,
        mv_stride,
        conf_stride,
        ring_frames,
    };
    let preset = StabilizeStrength::VERY_HIGH.preset();
    let sigma_est = 0.0;

    // 1-tap integer fast path: identical checkerboard across slots with |frac| < 0.05 has zero blur.
    let mut checkerboard = Vec::with_capacity((width * height) as usize);
    for row in 0..height {
        for col in 0..width {
            checkerboard.push(if (row + col) % 2 == 0 { 0.2 } else { 0.8 });
        }
    }
    let mut fast_frames = Vec::with_capacity(3 * checkerboard.len());
    for _ in 0..3 {
        fast_frames.extend_from_slice(&checkerboard);
    }
    let mut fast_mv = vec![0.0_f32; neighbours as usize * mv_stride as usize];
    for nb_k in 0..neighbours as usize {
        for block_idx in 0..blocks {
            fast_mv[nb_k * mv_stride as usize + block_idx * 2] = 0.03;
            fast_mv[nb_k * mv_stride as usize + block_idx * 2 + 1] = -0.02;
        }
    }
    let high_conf = vec![1.0_f32; neighbours as usize * conf_stride as usize];
    let fast_out = run_fir_gpu(
        &client,
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        &fast_frames,
        &fast_mv,
        &high_conf,
        &[0, 2],
    );
    assert_eq!(
        fast_out, checkerboard,
        "1-tap fast path must preserve sharp checkerboard with zero rounding drift"
    );

    // Catmull-Rom anti-ringing envelope clamp at half-pixel shift on a sharp step edge.
    let mut step_nb = vec![0.2_f32; (width * height) as usize];
    for row in 0..height {
        for col in 16..width {
            step_nb[(row * width + col) as usize] = 0.8;
        }
    }
    let mut step_centre = vec![0.2_f32; (width * height) as usize];
    for row in 0..height {
        for col in 0..width {
            let val = if col < 15 {
                0.2
            } else if col == 15 {
                0.5
            } else {
                0.8
            };
            step_centre[(row * width + col) as usize] = val;
        }
    }
    let mut step_frames = Vec::with_capacity(3 * step_nb.len());
    step_frames.extend_from_slice(&step_nb);
    step_frames.extend_from_slice(&step_centre);
    step_frames.extend_from_slice(&step_nb);
    let mut half_mv = vec![0.0_f32; neighbours as usize * mv_stride as usize];
    for nb_k in 0..neighbours as usize {
        for block_idx in 0..blocks {
            half_mv[nb_k * mv_stride as usize + block_idx * 2] = 0.5;
        }
    }
    let expected = cpu_stabilise_fir(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        &step_frames,
        &half_mv,
        &high_conf,
        &[0, 2],
    );
    let actual = run_fir_gpu(
        &client,
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        &step_frames,
        &half_mv,
        &high_conf,
        &[0, 2],
    );
    let max_diff = expected
        .iter()
        .zip(actual.iter())
        .map(|(exp, act)| (exp - act).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "Catmull-Rom half-pixel parity failed: max_abs_diff={max_diff}"
    );
    assert!(
        actual.iter().all(|&val| (0.2 - 1e-6..=0.8 + 1e-6).contains(&val)),
        "Catmull-Rom output must remain inside 2x2 anti-ringing bounds 0.2..=0.8"
    );
}

#[test]
fn ring_slot_boundary_isolation_never_bleeds_adjacent_slots() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 32_u32;
    let height = 24_u32;
    let grid = fine_motion_ctx(width, height, 0, align);
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let mv_stride = grid.mv_stride();
    let conf_stride = grid.conf_stride();
    let ring_frames = 5_u32;
    let neighbours = 2_u32;
    let geom = StabiliseFirGeometry {
        width,
        height,
        channels: 1,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        neighbours,
        mv_stride,
        conf_stride,
        ring_frames,
    };

    let frame_elems = (width * height) as usize;
    let mut frames = vec![0.95_f32; ring_frames as usize * frame_elems];
    // Slots 0 and ring_frames - 1 hold 0.25; adjacent slots 1 and ring_frames - 2 hold 0.95.
    // Centre slot 2 holds 0.25 so any bleed from slots 1 or 3 into slots 0 or 4 stands out immediately.
    for slot in [0_usize, 2, 4] {
        let start = slot * frame_elems;
        frames[start..start + frame_elems].fill(0.25);
    }

    let mut subpixel_mv = vec![0.0_f32; neighbours as usize * mv_stride as usize];
    for block_idx in 0..blocks {
        // Neighbour 0 (slot 0) warps outward top-left (-3.5, -3.5) near the buffer start.
        subpixel_mv[block_idx * 2] = -3.5;
        subpixel_mv[block_idx * 2 + 1] = -3.5;
        // Neighbour 1 (slot 4) warps outward bottom-right (+3.5, +3.5) near the buffer end.
        subpixel_mv[mv_stride as usize + block_idx * 2] = 3.5;
        subpixel_mv[mv_stride as usize + block_idx * 2 + 1] = 3.5;
    }
    let confidence = vec![1.0_f32; neighbours as usize * conf_stride as usize];
    let preset = StabilizeStrength::VERY_HIGH.preset();
    let sigma_est = 2.0 / 255.0;

    let expected = cpu_stabilise_fir(
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        2,
        &frames,
        &subpixel_mv,
        &confidence,
        &[0, 4],
    );
    let actual = run_fir_gpu(
        &client,
        &geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        2,
        &frames,
        &subpixel_mv,
        &confidence,
        &[0, 4],
    );

    let max_diff = expected
        .iter()
        .zip(actual.iter())
        .map(|(exp, act)| (exp - act).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "ring slot boundary isolation failed against CPU: max_abs_diff={max_diff}"
    );
    assert!(
        actual.iter().all(|&val| (val - 0.25).abs() < 1e-5),
        "outward border MVs must never bleed adjacent 0.95 ring slots"
    );
}

#[test]
fn launch_stabilise_fir_validates_geometry_and_handles_zero_neighbours_passthrough() {
    let client = test_gpu_client();
    let width = 16_u32;
    let height = 16_u32;
    let blocks_x = 4_u32;
    let blocks_y = 4_u32;
    let blocks = blocks_x * blocks_y;
    let mv_stride = blocks * 2;
    let conf_stride = blocks;
    let ring_frames = 3_u32;
    let preset = StabilizeStrength::MEDIUM.preset();
    let sigma_est = 1.0 / 255.0;

    let frame_elems = (width * height) as usize;
    let frames = synthetic_fir_ring(width, height, 1, ring_frames);
    let frames_gpu = client.upload(&frames).expect("upload frames");
    let mv_gpu = client
        .upload(&vec![0.0_f32; (2 * mv_stride) as usize])
        .expect("upload mv");
    let conf_gpu = client
        .upload(&vec![1.0_f32; (2 * conf_stride) as usize])
        .expect("upload conf");
    let slots_gpu = client.upload(&[0_u32, 2]).expect("upload slots");
    let out_gpu = client
        .alloc(u64::from(width * height) * WORD_BYTES)
        .expect("alloc out");
    let tiny_gpu = client.upload(&[0.0_f32]).expect("upload tiny");

    let valid_geom = StabiliseFirGeometry {
        width,
        height,
        channels: 1,
        blocks_x,
        blocks_y,
        neighbours: 2,
        mv_stride,
        conf_stride,
        ring_frames,
    };

    for bad_channels in [0_u32, 3_u32] {
        let bad_geom = StabiliseFirGeometry {
            channels: bad_channels,
            ..valid_geom
        };
        let err = launch_stabilise_fir(
            &client,
            &bad_geom,
            preset,
            StabilizeSmoothing::OFF,
            sigma_est,
            0,
            StabiliseFirBindings {
                frames: frames_gpu.whole(),
                subpixel_mv: mv_gpu.whole(),
                confidence: conf_gpu.whole(),
                neighbour_slots: slots_gpu.whole(),
                output: out_gpu.whole(),
            },
        )
        .expect_err("invalid channel count must return ChannelCount");
        assert!(
            matches!(err, GpuError::ChannelCount { .. }),
            "expected ChannelCount for channels={bad_channels}, got {err:?}"
        );
    }

    let bad_geoms = [
        StabiliseFirGeometry {
            width: 0,
            ..valid_geom
        },
        StabiliseFirGeometry {
            height: 0,
            ..valid_geom
        },
        StabiliseFirGeometry {
            ring_frames: 0,
            ..valid_geom
        },
        StabiliseFirGeometry {
            neighbours: MAX_NEIGHBOURS + 1,
            ..valid_geom
        },
        StabiliseFirGeometry {
            mv_stride: blocks * 2 - 1,
            ..valid_geom
        },
        StabiliseFirGeometry {
            conf_stride: blocks - 1,
            ..valid_geom
        },
    ];

    for bad_geom in bad_geoms {
        let err = launch_stabilise_fir(
            &client,
            &bad_geom,
            preset,
            StabilizeSmoothing::OFF,
            sigma_est,
            0,
            StabiliseFirBindings {
                frames: frames_gpu.whole(),
                subpixel_mv: mv_gpu.whole(),
                confidence: conf_gpu.whole(),
                neighbour_slots: slots_gpu.whole(),
                output: out_gpu.whole(),
            },
        )
        .expect_err("invalid geometry must return LaunchMismatch");
        assert!(
            matches!(err, GpuError::LaunchMismatch { .. }),
            "expected LaunchMismatch for {bad_geom:?}, got {err:?}"
        );
    }

    // centre_slot >= ring_frames must fail.
    let err = launch_stabilise_fir(
        &client,
        &valid_geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        ring_frames,
        StabiliseFirBindings {
            frames: frames_gpu.whole(),
            subpixel_mv: mv_gpu.whole(),
            confidence: conf_gpu.whole(),
            neighbour_slots: slots_gpu.whole(),
            output: out_gpu.whole(),
        },
    )
    .expect_err("centre_slot >= ring_frames must fail");
    assert!(matches!(err, GpuError::LaunchMismatch { .. }));

    // Undersized buffers must fail.
    let err = launch_stabilise_fir(
        &client,
        &valid_geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        StabiliseFirBindings {
            frames: tiny_gpu.whole(),
            subpixel_mv: mv_gpu.whole(),
            confidence: conf_gpu.whole(),
            neighbour_slots: slots_gpu.whole(),
            output: out_gpu.whole(),
        },
    )
    .expect_err("undersized frames buffer must fail");
    assert!(matches!(err, GpuError::LaunchMismatch { .. }));

    // neighbours == 0 with WORD_BYTES dummy buffers succeeds as bit-exact passthrough.
    let zero_nb_geom = StabiliseFirGeometry {
        neighbours: 0,
        ..valid_geom
    };
    let dummy_u32 = client.upload(&[u32::MAX]).expect("upload dummy u32");
    launch_stabilise_fir(
        &client,
        &zero_nb_geom,
        preset,
        StabilizeSmoothing::OFF,
        sigma_est,
        1,
        StabiliseFirBindings {
            frames: frames_gpu.whole(),
            subpixel_mv: tiny_gpu.whole(),
            confidence: tiny_gpu.whole(),
            neighbour_slots: dummy_u32.whole(),
            output: out_gpu.whole(),
        },
    )
    .expect("neighbours == 0 with WORD_BYTES dummy buffers must succeed");

    let actual: Vec<f32> = client.read(&out_gpu).expect("read zero-neighbour output");
    let expected = &frames[frame_elems..2 * frame_elems];
    for (idx, (&act, &exp)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            act.to_bits(),
            exp.to_bits(),
            "zero-neighbour passthrough differed at elem {idx}"
        );
    }
}
