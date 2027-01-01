use super::reference::{assert_stabilise_gpu_cpu_parity, make_geom, run_stabilise_gpu, synthetic_ring};
use crate::gpu::{GpuError, WORD_BYTES};
use crate::nl4d::stabilise::kernels::{
    MAX_NEIGHBOURS,
    MAX_RING_FRAMES,
    StabiliseBindings,
    StabiliseBlendBindings,
    StabiliseWeightsBindings,
    launch_stabilise,
    launch_stabilise_blend,
    launch_stabilise_weights,
    pack_neighbour_slots,
};
use crate::nl4d::stabilise::{StabilizeSmoothing, StabilizeStrength};
use crate::testing::test_gpu_client;

fn build_varied_fields(
    blocks_x: u32,
    blocks_y: u32,
    neighbours: u32,
    mv_stride: u32,
    conf_stride: u32,
) -> (Vec<f32>, Vec<f32>) {
    let blocks = (blocks_x * blocks_y) as usize;
    let mut subpixel_mv = vec![0.0_f32; (neighbours * mv_stride) as usize];
    let mut confidence = vec![0.0_f32; (neighbours * conf_stride) as usize];

    for nb_k in 0..neighbours as usize {
        let mv_base = nb_k * mv_stride as usize;
        let conf_base = nb_k * conf_stride as usize;
        for block_idx in 0..blocks {
            let phase = (nb_k * 17 + block_idx * 13) as f32;
            subpixel_mv[mv_base + block_idx * 2] = 0.65 * (phase * 0.21).sin();
            subpixel_mv[mv_base + block_idx * 2 + 1] = 0.65 * (phase * 0.17).cos();
            confidence[conf_base + block_idx] = -0.30 + 1.25 * ((nb_k + block_idx) % 7) as f32 / 6.0;
        }
    }

    (subpixel_mv, confidence)
}

#[test]
fn gpu_matches_cpu_reference_on_odd_dims_and_tiny_planes() {
    let client = test_gpu_client();
    let cases = [(1_u32, 1_u32), (5, 7), (37, 29), (65, 51)];

    for (width, height) in cases {
        for channels in [1_u32, 2] {
            let geom = make_geom(width, height, channels, 2);
            let ring = synthetic_ring(width, height, channels, geom.ring_frames);
            let (mv, conf) = build_varied_fields(
                geom.blocks_x,
                geom.blocks_y,
                geom.neighbours,
                geom.mv_stride,
                geom.conf_stride,
            );
            let slots = [0_u32, 1, 3, 4];

            assert_stabilise_gpu_cpu_parity(
                &client,
                &geom,
                StabilizeStrength::MEDIUM.preset(),
                StabilizeSmoothing::OFF,
                2,
                &ring,
                &mv,
                &conf,
                &slots,
                1e-5,
            );
        }
    }
}

#[test]
fn gpu_matches_cpu_reference_across_radii_r1_r2_r4_r8_and_mixed_slots() {
    let client = test_gpu_client();

    for radius in [1_u32, 2, 4, 8] {
        let geom = make_geom(35, 27, 1, radius);
        let ring = synthetic_ring(geom.width, geom.height, geom.channels, geom.ring_frames);
        let (mv, conf) = build_varied_fields(
            geom.blocks_x,
            geom.blocks_y,
            geom.neighbours,
            geom.mv_stride,
            geom.conf_stride,
        );

        let full_slots: Vec<u32> = (0..geom.ring_frames).filter(|&slot| slot != radius).collect();
        let sparse_slots: Vec<u32> = full_slots
            .iter()
            .enumerate()
            .map(|(idx, &slot)| if idx % 2 == 0 { slot } else { u32::MAX })
            .collect();

        for slots in [&full_slots, &sparse_slots] {
            assert_stabilise_gpu_cpu_parity(
                &client,
                &geom,
                StabilizeStrength::HIGH.preset(),
                StabilizeSmoothing::OFF,
                radius,
                &ring,
                &mv,
                &conf,
                slots,
                1e-5,
            );
        }
    }

    let geom = make_geom(32, 24, 2, 2);
    let ring = synthetic_ring(geom.width, geom.height, geom.channels, geom.ring_frames);
    let (mv, conf) = build_varied_fields(
        geom.blocks_x,
        geom.blocks_y,
        geom.neighbours,
        geom.mv_stride,
        geom.conf_stride,
    );
    let slots = [0_u32, 1, 3, 4];

    for strength in StabilizeStrength::ALL {
        assert_stabilise_gpu_cpu_parity(
            &client,
            &geom,
            strength.preset(),
            StabilizeSmoothing::OFF,
            2,
            &ring,
            &mv,
            &conf,
            &slots,
            1e-5,
        );
    }
}

#[test]
fn all_inactive_neighbour_slots_passthrough_bit_exact() {
    let client = test_gpu_client();
    let geom = make_geom(29, 23, 2, 2);
    let ring = synthetic_ring(geom.width, geom.height, geom.channels, geom.ring_frames);
    let (mv, conf) = build_varied_fields(
        geom.blocks_x,
        geom.blocks_y,
        geom.neighbours,
        geom.mv_stride,
        geom.conf_stride,
    );
    let inactive_slots = vec![u32::MAX; geom.neighbours as usize];
    let centre_slot = 2_u32;

    let gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::VERY_HIGH.preset(),
        StabilizeSmoothing::OFF,
        centre_slot,
        &ring,
        &mv,
        &conf,
        &inactive_slots,
    );

    let frame_elems = (geom.width * geom.height * geom.channels) as usize;
    let centre_start = centre_slot as usize * frame_elems;
    let expected = &ring[centre_start..centre_start + frame_elems];

    assert_eq!(
        gpu.output, expected,
        "all-inactive neighbour slots must passthrough centre bit-identically"
    );
    assert!(
        gpu.block_weights.iter().all(|&weight| weight == 0.0),
        "all-inactive neighbour slots must zero block_weights"
    );
}

#[test]
fn frac_fast_path_preserves_checkerboard_and_catmull_rom_anti_rings_step_edge() {
    let client = test_gpu_client();
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_geom(width, height, 1, 1);
    let frame_elems = (width * height) as usize;

    // Sharp checkerboard with tiny fractional MV (0.03 < FRAC_FAST_PATH) -> bit-exact preservation.
    let mut checker = vec![0.0_f32; frame_elems];
    for py in 0..height {
        for px in 0..width {
            checker[(py * width + px) as usize] = if ((px + py) & 1) == 0 { 0.20 } else { 0.80 };
        }
    }
    let mut ring = Vec::with_capacity(geom.ring_frames as usize * frame_elems);
    for _ in 0..geom.ring_frames {
        ring.extend_from_slice(&checker);
    }

    let blocks = (geom.blocks_x * geom.blocks_y) as usize;
    let mut small_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    for nb_k in 0..geom.neighbours as usize {
        for block_idx in 0..blocks {
            small_mv[nb_k * geom.mv_stride as usize + block_idx * 2] = 0.03;
            small_mv[nb_k * geom.mv_stride as usize + block_idx * 2 + 1] = -0.02;
        }
    }
    let conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let slots = [0_u32, 2];

    let gpu_checker = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::VERY_HIGH.preset(),
        StabilizeSmoothing::OFF,
        1,
        &ring,
        &small_mv,
        &conf,
        &slots,
    );
    assert_eq!(
        gpu_checker.output, checker,
        "FRAC_FAST_PATH (< 0.05) must preserve sharp checkerboard bit-identically"
    );

    // Step edge [0.2, 0.8] warped by half-pixel (+0.5, 0.0) in Pass 2 must stay inside [0.2, 0.8].
    let mut step_frame = vec![0.0_f32; frame_elems];
    for py in 0..height {
        for px in 0..width {
            step_frame[(py * width + px) as usize] = if px < width / 2 { 0.20 } else { 0.80 };
        }
    }
    let mut step_ring = Vec::with_capacity(geom.ring_frames as usize * frame_elems);
    for _ in 0..geom.ring_frames {
        step_ring.extend_from_slice(&step_frame);
    }

    let mut half_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    for nb_k in 0..geom.neighbours as usize {
        for block_idx in 0..blocks {
            half_mv[nb_k * geom.mv_stride as usize + block_idx * 2] = 0.5;
        }
    }
    let half_weights = vec![0.45_f32; (geom.neighbours * geom.conf_stride) as usize];

    let frames_buf = client.upload(&step_ring).expect("upload step ring");
    let mv_buf = client.upload(&half_mv).expect("upload half mv");
    let weights_buf = client.upload(&half_weights).expect("upload weights");
    let out_buf = client.alloc((frame_elems * 4) as u64).expect("alloc output");

    launch_stabilise_blend(
        &client,
        &geom,
        1,
        &slots,
        StabiliseBlendBindings {
            frames: frames_buf.whole(),
            subpixel_mv: mv_buf.whole(),
            block_weights: weights_buf.whole(),
            output: out_buf.whole(),
        },
    )
    .expect("launch_stabilise_blend");

    let step_out: Vec<f32> = client.read(&out_buf).expect("read step output");
    for (idx, &value) in step_out.iter().enumerate() {
        assert!(
            (0.20 - 1e-6..=0.80 + 1e-6).contains(&value),
            "Catmull-Rom 2x2 anti-ringing violated at pixel {idx}: got {value}"
        );
    }
}

#[test]
fn ring_slot_boundary_isolation_never_bleeds_adjacent_slots() {
    let client = test_gpu_client();
    let width = 24_u32;
    let height = 24_u32;
    let geom = make_geom(width, height, 1, 1);
    let frame_elems = (width * height) as usize;

    // Slot 0 = poison 0.99, Slot 1 (centre) = 0.50, Slot 2 (neighbour) = 0.50.
    // Use outward MVs (+/-3.5, +/-64.0) targeting slot 2; none may bleed from slot 0 or slot 1.
    let mut ring = vec![0.0_f32; geom.ring_frames as usize * frame_elems];
    ring[0..frame_elems].fill(0.99);
    ring[frame_elems..2 * frame_elems].fill(0.50);
    ring[2 * frame_elems..3 * frame_elems].fill(0.50);

    let blocks = (geom.blocks_x * geom.blocks_y) as usize;
    let mut mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    for block_idx in 0..blocks {
        mv[block_idx * 2] = -3.5;
        mv[block_idx * 2 + 1] = -3.5;
        let second = geom.mv_stride as usize + block_idx * 2;
        mv[second] = 64.0;
        mv[second + 1] = 64.0;
    }
    let conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let slots = [2_u32, 2_u32];

    let gpu = run_stabilise_gpu(
        &client,
        &geom,
        StabilizeStrength::VERY_HIGH.preset(),
        StabilizeSmoothing::OFF,
        1,
        &ring,
        &mv,
        &conf,
        &slots,
    );

    for (idx, &value) in gpu.output.iter().enumerate() {
        assert!(
            (value - 0.50).abs() < 1e-6,
            "outward border MV bled adjacent ring slot at pixel {idx}: got {value}"
        );
    }
}

#[test]
fn launch_stabilise_validates_geometry_and_handles_zero_neighbours_passthrough() {
    let client = test_gpu_client();
    let geom = make_geom(16, 16, 1, 1);
    let ring = synthetic_ring(geom.width, geom.height, geom.channels, geom.ring_frames);
    let mv_len = (geom.neighbours * geom.mv_stride) as usize;
    let conf_len = (geom.neighbours * geom.conf_stride) as usize;

    let frames_buf = client.upload(&ring).expect("upload frames");
    let mv_buf = client.upload(&vec![0.0_f32; mv_len]).expect("upload mv");
    let conf_buf = client.upload(&vec![1.0_f32; conf_len]).expect("upload conf");
    let slots = [0_u32, 2_u32];
    let weights_buf = client.alloc((conf_len * 4) as u64).expect("alloc weights");
    let output_buf = client
        .alloc((geom.width * geom.height * geom.channels * 4) as u64)
        .expect("alloc output");
    let tiny_buf = client.alloc(WORD_BYTES).expect("alloc tiny");

    let preset = StabilizeStrength::MEDIUM.preset();

    let mut bad_channels = geom;
    bad_channels.channels = 3;
    assert!(matches!(
        launch_stabilise_weights(
            &client,
            &bad_channels,
            preset,
            StabilizeSmoothing::OFF,
            0.0,
            1,
            &slots,
            StabiliseWeightsBindings {
                frames: frames_buf.whole(),
                subpixel_mv: mv_buf.whole(),
                confidence: conf_buf.whole(),
                block_weights: weights_buf.whole(),
            },
        ),
        Err(GpuError::ChannelCount { channels: 3, .. })
    ));

    let invalid_geoms = [
        {
            let mut g = geom;
            g.width = 0;
            g
        },
        {
            let mut g = geom;
            g.height = 0;
            g
        },
        {
            let mut g = geom;
            g.blocks_x = 0;
            g
        },
        {
            let mut g = geom;
            g.blocks_y = 0;
            g
        },
        {
            let mut g = geom;
            g.ring_frames = 0;
            g
        },
        {
            let mut g = geom;
            g.ring_frames = MAX_RING_FRAMES;
            g
        },
        {
            let mut g = geom;
            g.neighbours = MAX_NEIGHBOURS + 1;
            g
        },
        {
            let mut g = geom;
            g.mv_stride = 1;
            g
        },
        {
            let mut g = geom;
            g.conf_stride = 1;
            g
        },
    ];

    for bad_geom in invalid_geoms {
        assert!(matches!(
            launch_stabilise(
                &client,
                &bad_geom,
                preset,
                StabilizeSmoothing::OFF,
                0.0,
                0,
                &slots,
                StabiliseBindings {
                    frames: frames_buf.whole(),
                    subpixel_mv: mv_buf.whole(),
                    confidence: conf_buf.whole(),
                    block_weights: weights_buf.whole(),
                    output: output_buf.whole(),
                },
            ),
            Err(GpuError::LaunchMismatch { .. })
        ));
    }

    assert!(matches!(
        launch_stabilise_blend(
            &client,
            &geom,
            geom.ring_frames,
            &slots,
            StabiliseBlendBindings {
                frames: frames_buf.whole(),
                subpixel_mv: mv_buf.whole(),
                block_weights: weights_buf.whole(),
                output: output_buf.whole(),
            },
        ),
        Err(GpuError::LaunchMismatch {
            what: "centre_slot",
            ..
        })
    ));

    assert!(matches!(
        launch_stabilise_weights(
            &client,
            &geom,
            preset,
            StabilizeSmoothing::OFF,
            0.0,
            1,
            &slots,
            StabiliseWeightsBindings {
                frames: frames_buf.whole(),
                subpixel_mv: mv_buf.whole(),
                confidence: conf_buf.whole(),
                block_weights: tiny_buf.whole(),
            },
        ),
        Err(GpuError::LaunchMismatch { .. })
    ));

    assert!(matches!(
        launch_stabilise_blend(
            &client,
            &geom,
            1,
            &slots,
            StabiliseBlendBindings {
                frames: frames_buf.whole(),
                subpixel_mv: mv_buf.whole(),
                block_weights: weights_buf.whole(),
                output: tiny_buf.whole(),
            },
        ),
        Err(GpuError::LaunchMismatch { .. })
    ));

    // Zero neighbours with WORD_BYTES dummy slices must passthrough centre bit-identically.
    let zero_geom = make_geom(16, 16, 1, 0);
    let zero_frame = synthetic_ring(16, 16, 1, 1);
    let zero_frames_buf = client.upload(&zero_frame).expect("upload zero_frame");
    let zero_out_buf = client
        .alloc((zero_frame.len() * 4) as u64)
        .expect("alloc zero_out");

    launch_stabilise(
        &client,
        &zero_geom,
        preset,
        StabilizeSmoothing::OFF,
        0.0,
        0,
        &[],
        StabiliseBindings {
            frames: zero_frames_buf.whole(),
            subpixel_mv: tiny_buf.whole(),
            confidence: tiny_buf.whole(),
            block_weights: tiny_buf.whole(),
            output: zero_out_buf.whole(),
        },
    )
    .expect("zero-neighbour passthrough");

    let zero_out: Vec<f32> = client.read(&zero_out_buf).expect("read zero_out");
    assert_eq!(
        zero_out, zero_frame,
        "neighbours == 0 must passthrough centre bit-identically"
    );
}

#[test]
fn pack_neighbour_slots_roundtrips_all_sixteen_lanes_and_sentinels() {
    let unpack = |packed: &[u32; 4], idx: usize| -> u32 {
        let byte = (packed[idx >> 2] >> ((idx & 3) * 8)) & 0xFF;
        if byte == 0xFF { u32::MAX } else { byte }
    };

    let mixed: [u32; 16] = [
        0,
        u32::MAX,
        2,
        3,
        4,
        5,
        u32::MAX,
        7,
        8,
        9,
        10,
        u32::MAX,
        12,
        13,
        15,
        16,
    ];
    let packed_mixed = pack_neighbour_slots(&mixed);
    for (idx, &expected) in mixed.iter().enumerate() {
        assert_eq!(
            unpack(&packed_mixed, idx),
            expected,
            "lane {idx} must roundtrip through [u32; 4] packing"
        );
    }

    let packed_short = pack_neighbour_slots(&[1, 3, u32::MAX, 5]);
    assert_eq!(unpack(&packed_short, 0), 1);
    assert_eq!(unpack(&packed_short, 1), 3);
    assert_eq!(unpack(&packed_short, 2), u32::MAX);
    assert_eq!(unpack(&packed_short, 3), 5);
    for idx in 4..16 {
        assert_eq!(
            unpack(&packed_short, idx),
            u32::MAX,
            "trailing lane {idx} must default to 0xFF sentinel"
        );
    }

    let all_inactive = [u32::MAX; 16];
    assert_eq!(
        pack_neighbour_slots(&all_inactive),
        [u32::MAX; 4],
        "all-inactive slots must pack to all-0xFF bytes"
    );
}

#[test]
fn lds_catmull_rom_matches_cpu_across_border_blocks_and_pot_boundaries() {
    let client = test_gpu_client();
    let mv_cases = [
        (0.049_f32, -0.049_f32),
        (0.051, -0.051),
        (0.37, -0.73),
        (-1.63, 2.27),
    ];

    for channels in [1_u32, 2] {
        let geom = make_geom(264, 136, channels, 2);
        let ring = synthetic_ring(geom.width, geom.height, geom.channels, geom.ring_frames);
        let blocks = (geom.blocks_x * geom.blocks_y) as usize;
        let mut mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
        let conf = vec![0.95_f32; (geom.neighbours * geom.conf_stride) as usize];

        for nb_k in 0..geom.neighbours as usize {
            let (vx, vy) = mv_cases[nb_k % mv_cases.len()];
            let base = nb_k * geom.mv_stride as usize;
            for block_idx in 0..blocks {
                mv[base + block_idx * 2] = vx;
                mv[base + block_idx * 2 + 1] = vy;
            }
        }

        let slots = [0_u32, 1, 3, 4];
        assert_stabilise_gpu_cpu_parity(
            &client,
            &geom,
            StabilizeStrength::HIGH.preset(),
            StabilizeSmoothing::OFF,
            2,
            &ring,
            &mv,
            &conf,
            &slots,
            1e-5,
        );

        let first = run_stabilise_gpu(
            &client,
            &geom,
            StabilizeStrength::HIGH.preset(),
            StabilizeSmoothing::OFF,
            2,
            &ring,
            &mv,
            &conf,
            &slots,
        );
        let second = run_stabilise_gpu(
            &client,
            &geom,
            StabilizeStrength::HIGH.preset(),
            StabilizeSmoothing::OFF,
            2,
            &ring,
            &mv,
            &conf,
            &slots,
        );
        assert_eq!(
            first.block_weights, second.block_weights,
            "ch={channels}: stabilise_weights must be bit-exact deterministic across runs"
        );
        assert_eq!(
            first.output, second.output,
            "ch={channels}: stabilise output must be bit-exact deterministic across runs"
        );
    }
}
