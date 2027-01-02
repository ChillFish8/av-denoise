use super::reference::{assert_wiener_gpu_cpu_parity, run_gpu_wiener};
use crate::engine::align::StorageAlign;
use crate::gpu::{GpuError, WORD_BYTES};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::wiener::WienerStrength;
use crate::nl4d::wiener::kernels::{
    BLOCK_PIXELS,
    MAX_NEIGHBOURS,
    WienerFilterBindings,
    WienerGeometry,
    WienerOverlapBindings,
    launch_wiener_filter,
    launch_wiener_filter_fallback,
    launch_wiener_filter_sub,
    launch_wiener_overlap,
};
use crate::testing::test_gpu_client;
use crate::tune::DeviceLimits;

fn lcg_next(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    ((*state >> 40) as f32) / ((1_u64 << 24) as f32)
}

fn synth_ring_and_fields(
    geom: &WienerGeometry,
    seed: u64,
    sparse_slots: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<u32>) {
    let mut rng = seed;
    let frame_elems = (geom.width * geom.height * geom.channels) as usize;
    let ring_frames = geom.ring_frames as usize;
    let mut base = vec![0.0_f32; frame_elems];

    for py in 0..geom.height as usize {
        for px in 0..geom.width as usize {
            for lane in 0..geom.channels as usize {
                let idx = (py * geom.width as usize + px) * geom.channels as usize + lane;
                let grad = 0.25
                    + 0.40 * ((px as f32 + 0.5) / geom.width as f32)
                    + 0.20 * ((py as f32 + 0.5) / geom.height as f32);
                let wave = 0.04 * ((px as f32 * 0.7 + lane as f32).sin() * (py as f32 * 0.5).cos());
                base[idx] = (grad + wave).clamp(0.05, 0.95);
            }
        }
    }

    let mut frames = vec![0.0_f32; ring_frames * frame_elems];
    for slot in 0..ring_frames {
        let base_off = slot * frame_elems;
        for idx in 0..frame_elems {
            let noise = (lcg_next(&mut rng) - 0.5) * (6.0 / 255.0);
            frames[base_off + idx] = (base[idx] + noise).clamp(0.0, 1.0);
        }
    }

    let mv_len = (geom.neighbours * geom.mv_stride) as usize;
    let conf_len = (geom.neighbours * geom.conf_stride) as usize;
    let mut subpixel_mv = vec![0.0_f32; mv_len];
    let mut confidence = vec![1.0_f32; conf_len];
    let blocks = (geom.blocks_x * geom.blocks_y) as usize;

    for nb_k in 0..geom.neighbours as usize {
        for blk in 0..blocks {
            let mv_idx = nb_k * geom.mv_stride as usize + blk * 2;
            subpixel_mv[mv_idx] = (lcg_next(&mut rng) - 0.5) * 1.5;
            subpixel_mv[mv_idx + 1] = (lcg_next(&mut rng) - 0.5) * 1.5;
            let conf_idx = nb_k * geom.conf_stride as usize + blk;
            confidence[conf_idx] = if lcg_next(&mut rng) < 0.08 { -1.0 } else { 0.85 };
        }
    }

    let mut neighbour_slots = Vec::with_capacity(geom.neighbours as usize);
    for nb_k in 0..geom.neighbours {
        let slot = if sparse_slots && nb_k % 2 == 1 {
            u32::MAX
        } else {
            (nb_k + 1) % geom.ring_frames
        };
        neighbour_slots.push(slot);
    }

    (frames, subpixel_mv, confidence, neighbour_slots)
}

#[test]
fn gpu_cpu_parity_across_odd_sizes_channels_radii_and_presets() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);

    let cases = [
        (1_u32, 1_u32, 1_u32, 1_u32, false, WienerStrength::MEDIUM),
        (5, 7, 2, 1, false, WienerStrength::HIGH),
        (37, 29, 1, 2, false, WienerStrength::LOW),
        (37, 29, 2, 2, true, WienerStrength::VERY_HIGH),
        (65, 51, 1, 4, false, WienerStrength::VERY_LOW),
        (23, 19, 2, 8, true, WienerStrength::HIGH),
    ];

    for (case_idx, &(width, height, channels, radius, sparse, strength)) in cases.iter().enumerate() {
        let grid = fine_motion_ctx(width, height, radius, align);
        let geom = WienerGeometry {
            width,
            height,
            channels,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            neighbours: 2 * radius,
            mv_stride: grid.mv_stride(),
            conf_stride: grid.conf_stride(),
            ring_frames: 2 * radius + 1,
        };
        let (frames, mv, conf, slots) = synth_ring_and_fields(&geom, 100 + case_idx as u64, sparse);
        let label = format!("{width}x{height} ch={channels} R={radius} sparse={sparse} {strength}");

        assert_wiener_gpu_cpu_parity(
            &client,
            &geom,
            strength.preset(),
            0,
            &frames,
            &mv,
            &conf,
            &slots,
            1.0e-5,
            &label,
        );
    }

    let grid = fine_motion_ctx(33, 25, 2, align);
    let geom = WienerGeometry {
        width: 33,
        height: 25,
        channels: 1,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        neighbours: 4,
        mv_stride: grid.mv_stride(),
        conf_stride: grid.conf_stride(),
        ring_frames: 5,
    };
    let (frames, mv, conf, slots) = synth_ring_and_fields(&geom, 999, false);

    for strength in WienerStrength::ALL {
        assert_wiener_gpu_cpu_parity(
            &client,
            &geom,
            strength.preset(),
            0,
            &frames,
            &mv,
            &conf,
            &slots,
            1.0e-5,
            &format!("all-presets level={}", strength.level()),
        );
    }
}

#[test]
fn zero_neighbours_and_all_inactive_slots_are_bit_exact_passthrough() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 21_u32;
    let height = 17_u32;
    let channels = 2_u32;
    let frame_elems = (width * height * channels) as usize;

    let mut centre = vec![0.0_f32; frame_elems];
    for (idx, val) in centre.iter_mut().enumerate() {
        *val = ((idx * 37) % 251) as f32 / 255.0;
    }

    // neighbours == 0 with 4-byte tiny_buf placeholders.
    let grid0 = fine_motion_ctx(width, height, 1, align);
    let geom0 = WienerGeometry {
        width,
        height,
        channels,
        blocks_x: grid0.blocks_x,
        blocks_y: grid0.blocks_y,
        neighbours: 0,
        mv_stride: 0,
        conf_stride: 0,
        ring_frames: 1,
    };
    let frames_gpu = client.upload(&centre).expect("upload centre");
    let tiny_buf = client.alloc(WORD_BYTES).expect("alloc tiny_buf");
    let out_gpu = client.upload(&vec![0.0_f32; frame_elems]).expect("alloc out");

    launch_wiener_filter(
        &client,
        &geom0,
        WienerStrength::VERY_HIGH.preset(),
        0,
        &[],
        WienerFilterBindings {
            frames: frames_gpu.whole(),
            subpixel_mv: tiny_buf.whole(),
            confidence: tiny_buf.whole(),
            filtered_blocks: tiny_buf.whole(),
        },
    )
    .expect("launch_wiener_filter with neighbours=0");

    launch_wiener_overlap(
        &client,
        &geom0,
        0,
        false,
        WienerOverlapBindings {
            frames: frames_gpu.whole(),
            filtered_blocks: tiny_buf.whole(),
            output: out_gpu.whole(),
        },
    )
    .expect("launch_wiener_overlap with neighbours=0");

    let out0: Vec<f32> = client.read(&out_gpu).expect("read out0");
    for (idx, (&got, &want)) in out0.iter().zip(centre.iter()).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "neighbours=0 pixel {idx} must be bit-exact"
        );
    }

    // All neighbour_slots == u32::MAX must also be bit-exact passthrough.
    let grid2 = fine_motion_ctx(width, height, 2, align);
    let geom2 = WienerGeometry {
        width,
        height,
        channels,
        blocks_x: grid2.blocks_x,
        blocks_y: grid2.blocks_y,
        neighbours: 4,
        mv_stride: grid2.mv_stride(),
        conf_stride: grid2.conf_stride(),
        ring_frames: 5,
    };
    let mut ring = vec![0.0_f32; 5 * frame_elems];
    ring[2 * frame_elems..3 * frame_elems].copy_from_slice(&centre);
    let mv = vec![0.0_f32; (4 * grid2.mv_stride()) as usize];
    let conf = vec![1.0_f32; (4 * grid2.conf_stride()) as usize];
    let slots = vec![u32::MAX; 4];

    let gpu = run_gpu_wiener(
        &client,
        &geom2,
        WienerStrength::VERY_HIGH.preset(),
        2,
        &ring,
        &mv,
        &conf,
        &slots,
    );
    for (idx, (&got, &want)) in gpu.output.iter().zip(centre.iter()).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "all-inactive pixel {idx} must be bit-exact"
        );
    }
    assert!(
        gpu.filtered_blocks.iter().all(|&val| val.to_bits() == 0),
        "all-inactive filtered_blocks must be exact 0.0"
    );
}

#[test]
fn frac_fast_path_checkerboard_and_border_clamp_isolation() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 32_u32;
    let height = 24_u32;
    let radius = 1_u32;
    let grid = fine_motion_ctx(width, height, radius, align);
    let geom = WienerGeometry {
        width,
        height,
        channels: 1,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        neighbours: 2,
        mv_stride: grid.mv_stride(),
        conf_stride: grid.conf_stride(),
        ring_frames: 3,
    };
    let frame_elems = (width * height) as usize;

    // 1-px checkerboard identical across all slots; tiny sub-pixel jitter within FRAC_FAST_PATH (0.04)
    // must snap to exact integer taps and yield 0-ULP passthrough.
    let mut checker = vec![0.0_f32; frame_elems];
    for py in 0..height as usize {
        for px in 0..width as usize {
            checker[py * width as usize + px] = if (px + py) % 2 == 0 { 0.25 } else { 0.75 };
        }
    }

    let mut ring = Vec::with_capacity(3 * frame_elems);
    ring.extend_from_slice(&checker);
    ring.extend_from_slice(&checker);
    ring.extend_from_slice(&checker);

    let mut mv = vec![0.0_f32; (2 * grid.mv_stride()) as usize];
    for nb_k in 0..2_usize {
        for blk in 0..(grid.blocks_x * grid.blocks_y) as usize {
            mv[nb_k * grid.mv_stride() as usize + blk * 2] = 0.04;
            mv[nb_k * grid.mv_stride() as usize + blk * 2 + 1] = -0.04;
        }
    }
    let conf = vec![1.0_f32; (2 * grid.conf_stride()) as usize];
    let slots = vec![0_u32, 2];

    let gpu = run_gpu_wiener(
        &client,
        &geom,
        WienerStrength::VERY_HIGH.preset(),
        1,
        &ring,
        &mv,
        &conf,
        &slots,
    );
    for (idx, (&got, &want)) in gpu.output.iter().zip(checker.iter()).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "FRAC_FAST_PATH checkerboard pixel {idx} must be bit-exact"
        );
    }

    // Border clamp-to-edge isolation: slot 0 and slot 2 hold extreme poison values (1.0) while
    // slot 1 is the centre (0.35) and only slot 1 is active via a duplicate constant neighbour in slot 1.
    // Even if slots 0/2 contain poison, clamping coordinates inside slot 1 must never bleed across slots.
    let mut isolated_ring = vec![1.0_f32; 3 * frame_elems];
    isolated_ring[frame_elems..2 * frame_elems].fill(0.35);
    let zero_mv = vec![0.0_f32; (2 * grid.mv_stride()) as usize];
    let iso_slots = vec![1_u32, 1];

    let iso_gpu = run_gpu_wiener(
        &client,
        &geom,
        WienerStrength::VERY_HIGH.preset(),
        1,
        &isolated_ring,
        &zero_mv,
        &conf,
        &iso_slots,
    );
    for (idx, &got) in iso_gpu.output.iter().enumerate() {
        assert_eq!(
            got.to_bits(),
            0.35_f32.to_bits(),
            "border clamp isolation pixel {idx} must not bleed from adjacent ring slots"
        );
    }
}

#[test]
fn kernel_launch_validation_rejects_bad_geometry_and_channels() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let grid = fine_motion_ctx(16, 16, 1, align);
    let base_geom = WienerGeometry {
        width: 16,
        height: 16,
        channels: 1,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        neighbours: 2,
        mv_stride: grid.mv_stride(),
        conf_stride: grid.conf_stride(),
        ring_frames: 3,
    };

    let frames = client.alloc(3 * 16 * 16 * WORD_BYTES).expect("frames");
    let mv = client
        .alloc(2 * u64::from(grid.mv_stride()) * WORD_BYTES)
        .expect("mv");
    let conf = client
        .alloc(2 * u64::from(grid.conf_stride()) * WORD_BYTES)
        .expect("conf");
    let slots = [0_u32, 2_u32];
    let filtered = client
        .alloc(u64::from(grid.blocks_x * grid.blocks_y) * BLOCK_PIXELS * WORD_BYTES)
        .expect("filtered");
    let output = client.alloc(16 * 16 * WORD_BYTES).expect("output");

    let mut bad_channels = base_geom;
    bad_channels.channels = 3;
    let err = launch_wiener_filter(
        &client,
        &bad_channels,
        WienerStrength::MEDIUM.preset(),
        0,
        &slots,
        WienerFilterBindings {
            frames: frames.whole(),
            subpixel_mv: mv.whole(),
            confidence: conf.whole(),
            filtered_blocks: filtered.whole(),
        },
    )
    .expect_err("channels=3 must fail");
    assert!(
        matches!(err, GpuError::ChannelCount { channels: 3, .. }),
        "got {err:?}"
    );

    let err = launch_wiener_filter(
        &client,
        &base_geom,
        WienerStrength::MEDIUM.preset(),
        3,
        &slots,
        WienerFilterBindings {
            frames: frames.whole(),
            subpixel_mv: mv.whole(),
            confidence: conf.whole(),
            filtered_blocks: filtered.whole(),
        },
    )
    .expect_err("centre_slot == ring_frames must fail");
    assert!(
        matches!(
            err,
            GpuError::LaunchMismatch {
                what: "centre_slot",
                ..
            }
        ),
        "got {err:?}"
    );

    let mut too_many_nb = base_geom;
    too_many_nb.neighbours = MAX_NEIGHBOURS + 1;
    let err = launch_wiener_filter(
        &client,
        &too_many_nb,
        WienerStrength::MEDIUM.preset(),
        0,
        &slots,
        WienerFilterBindings {
            frames: frames.whole(),
            subpixel_mv: mv.whole(),
            confidence: conf.whole(),
            filtered_blocks: filtered.whole(),
        },
    )
    .expect_err("neighbours > MAX_NEIGHBOURS must fail");
    assert!(
        matches!(
            err,
            GpuError::LaunchMismatch {
                what: "neighbours",
                ..
            }
        ),
        "got {err:?}"
    );

    let mut bad_mv_stride = base_geom;
    bad_mv_stride.mv_stride = 1;
    let err = launch_wiener_filter(
        &client,
        &bad_mv_stride,
        WienerStrength::MEDIUM.preset(),
        0,
        &slots,
        WienerFilterBindings {
            frames: frames.whole(),
            subpixel_mv: mv.whole(),
            confidence: conf.whole(),
            filtered_blocks: filtered.whole(),
        },
    )
    .expect_err("mv_stride < 2*blocks must fail in filter");
    assert!(
        matches!(
            err,
            GpuError::LaunchMismatch {
                what: "mv_stride",
                ..
            }
        ),
        "got {err:?}"
    );

    // Overlap does not bind subpixel_mv or confidence, so mv_stride=0 / conf_stride=0 succeeds.
    let mut zero_strides = base_geom;
    zero_strides.mv_stride = 0;
    zero_strides.conf_stride = 0;
    launch_wiener_overlap(
        &client,
        &zero_strides,
        0,
        false,
        WienerOverlapBindings {
            frames: frames.whole(),
            filtered_blocks: filtered.whole(),
            output: output.whole(),
        },
    )
    .expect("overlap ignores mv_stride/conf_stride");
}

#[test]
fn wiener_packed_slots_full_sixteen_neighbours_with_sentinels_matches_cpu() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let radius = 8_u32;
    let grid = fine_motion_ctx(25, 19, radius, align);
    let geom = WienerGeometry {
        width: 25,
        height: 19,
        channels: 1,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        neighbours: 2 * radius,
        mv_stride: grid.mv_stride(),
        conf_stride: grid.conf_stride(),
        ring_frames: 2 * radius + 1,
    };
    let (frames, mv, conf, mut slots) = synth_ring_and_fields(&geom, 4242, false);
    slots[0] = u32::MAX;
    slots[7] = u32::MAX;
    slots[15] = u32::MAX;

    assert_wiener_gpu_cpu_parity(
        &client,
        &geom,
        WienerStrength::HIGH.preset(),
        radius,
        &frames,
        &mv,
        &conf,
        &slots,
        1.0e-5,
        "16-neighbour packed slots with mixed active and 0xFF sentinels",
    );
}

#[test]
fn lds_catmull_rom_matches_cpu_across_border_blocks_and_pot_boundaries() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let mv_cases = [
        (0.049_f32, -0.049_f32),
        (0.051, -0.051),
        (0.37, -0.73),
        (-1.63, 2.27),
    ];

    for channels in [1_u32, 2] {
        let radius = 2_u32;
        let width = 264_u32;
        let height = 136_u32;
        let grid = fine_motion_ctx(width, height, radius, align);
        let geom = WienerGeometry {
            width,
            height,
            channels,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            neighbours: 2 * radius,
            mv_stride: grid.mv_stride(),
            conf_stride: grid.conf_stride(),
            ring_frames: 2 * radius + 1,
        };
        let (frames, _, _, slots) = synth_ring_and_fields(&geom, 777 + u64::from(channels), false);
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

        let first = assert_wiener_gpu_cpu_parity(
            &client,
            &geom,
            WienerStrength::HIGH.preset(),
            radius,
            &frames,
            &mv,
            &conf,
            &slots,
            1.0e-5,
            &format!("264x136 PoT+border ch={channels}"),
        );
        let second = run_gpu_wiener(
            &client,
            &geom,
            WienerStrength::HIGH.preset(),
            radius,
            &frames,
            &mv,
            &conf,
            &slots,
        );
        assert_eq!(
            first.filtered_blocks, second.filtered_blocks,
            "ch={channels}: wiener_filter must be bit-exact deterministic across runs"
        );
        assert_eq!(
            first.output, second.output,
            "ch={channels}: wiener output must be bit-exact deterministic across runs"
        );
    }
}

#[test]
fn wiener_filter_sub_matches_fallback_under_divergent_blocks() {
    let client = test_gpu_client();
    if DeviceLimits::from_gpu_client(&client).plane_size_min < 8 {
        return;
    }

    let align = StorageAlign::from_gpu_client(&client);
    let width = 67_u32;
    let height = 39_u32;
    let radius = 2_u32;
    let grid = fine_motion_ctx(width, height, radius, align);
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;

    for channels in [1_u32, 2] {
        let geom = WienerGeometry {
            width,
            height,
            channels,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            neighbours: 2 * radius,
            mv_stride: grid.mv_stride(),
            conf_stride: grid.conf_stride(),
            ring_frames: 2 * radius + 1,
        };
        let (mut frames, mut mv, mut conf, slots) =
            synth_ring_and_fields(&geom, 8080 + u64::from(channels), false);
        let frame_elems = (width * height * channels) as usize;

        // Force sibling blocks within each 8-block workgroup to diverge across every branch:
        // lane 0: occluded, lane 1: OOB MV, lane 2: near-integer fast path, lane 3: sub-pixel MV,
        // lane 4: g_sum == 0.0 (extreme neighbour mismatch > th_gate), lanes 5..7: mixed valid.
        for by in 0..grid.blocks_y as usize {
            for bx in 0..grid.blocks_x as usize {
                let blk = by * grid.blocks_x as usize + bx;
                let slot_in_wg = bx & 7;

                for nb_k in 0..geom.neighbours as usize {
                    let mv_idx = nb_k * geom.mv_stride as usize + blk * 2;
                    let conf_idx = nb_k * geom.conf_stride as usize + blk;

                    match slot_in_wg {
                        0 => {
                            conf[conf_idx] = -1.0;
                        },
                        1 => {
                            conf[conf_idx] = 0.95;
                            mv[mv_idx] = 500.0;
                            mv[mv_idx + 1] = -500.0;
                        },
                        2 => {
                            conf[conf_idx] = 0.95;
                            mv[mv_idx] = 0.02;
                            mv[mv_idx + 1] = -0.03;
                        },
                        3 => {
                            conf[conf_idx] = 0.95;
                            mv[mv_idx] = 0.43;
                            mv[mv_idx + 1] = -0.61;
                        },
                        4 => {
                            conf[conf_idx] = 0.95;
                            mv[mv_idx] = 0.0;
                            mv[mv_idx + 1] = 0.0;
                        },
                        _ => {
                            conf[conf_idx] = 0.90;
                            mv[mv_idx] = if (nb_k + bx) % 2 == 0 { 0.01 } else { -0.37 };
                            mv[mv_idx + 1] = if (nb_k + by) % 2 == 0 { 0.02 } else { 0.54 };
                        },
                    }
                }
            }
        }

        // Corrupt neighbour pixels covering lane-4 blocks so mse > th_gate -> g_sum == 0.0.
        for nb_slot in slots.iter().copied().filter(|&slot| slot != u32::MAX) {
            let slot_base = nb_slot as usize * frame_elems;
            for py in 0..height as usize {
                for px in 0..width as usize {
                    if ((px / 4) & 7) == 4 {
                        for lane in 0..channels as usize {
                            let idx = (py * width as usize + px) * channels as usize + lane;
                            frames[slot_base + idx] = if frames[idx] > 0.5 { 0.0 } else { 1.0 };
                        }
                    }
                }
            }
        }

        let frames_gpu = client.upload(&frames).expect("upload frames");
        let mv_gpu = client.upload(&mv).expect("upload mv");
        let conf_gpu = client.upload(&conf).expect("upload conf");
        let filtered_elems = blocks * BLOCK_PIXELS as usize * channels as usize;
        let out_fallback = client
            .upload(&vec![f32::from_bits(0x3f80_0000); filtered_elems])
            .expect("alloc fallback");
        let out_sub = client
            .upload(&vec![f32::from_bits(0x3f80_0000); filtered_elems])
            .expect("alloc sub");

        launch_wiener_filter_fallback(
            &client,
            &geom,
            WienerStrength::HIGH.preset(),
            0,
            &slots,
            WienerFilterBindings {
                frames: frames_gpu.whole(),
                subpixel_mv: mv_gpu.whole(),
                confidence: conf_gpu.whole(),
                filtered_blocks: out_fallback.whole(),
            },
        )
        .expect("launch_wiener_filter_fallback");

        launch_wiener_filter_sub(
            &client,
            &geom,
            WienerStrength::HIGH.preset(),
            0,
            &slots,
            WienerFilterBindings {
                frames: frames_gpu.whole(),
                subpixel_mv: mv_gpu.whole(),
                confidence: conf_gpu.whole(),
                filtered_blocks: out_sub.whole(),
            },
        )
        .expect("launch_wiener_filter_sub");

        let fallback_vals: Vec<f32> = client.read(&out_fallback).expect("read fallback");
        let sub_vals: Vec<f32> = client.read(&out_sub).expect("read sub");

        let mut max_diff = 0.0_f32;
        for (idx, (&fb, &sb)) in fallback_vals.iter().zip(sub_vals.iter()).enumerate() {
            assert!(
                sb.is_finite(),
                "ch={channels}: non-finite sub output at {idx}: {sb}"
            );
            let diff = (fb - sb).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 1.0e-5,
                "ch={channels}: filtered_blocks[{idx}] fallback={fb} sub={sb} diff={diff} > 1e-5"
            );
        }
        assert!(
            max_diff <= 1.0e-5,
            "ch={channels}: max diff {max_diff} exceeded 1e-5"
        );
    }
}
