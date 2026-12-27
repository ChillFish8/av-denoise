use super::reference::cpu_stabilise_fir;
use crate::engine::align::StorageAlign;
use crate::front::check_u32_indexable;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::stabilise::kernels::StabiliseFirGeometry;
use crate::nl4d::stabilise::{
    DenoisedDelayRing,
    Stabiliser,
    StabilizeSmoothing,
    StabilizeStrength,
    delay_ring_buffer_sizes,
    stabilise_buffer_sizes,
};
use crate::testing::test_gpu_client;

#[test]
fn stabilise_buffer_sizes_lists_fir_ring_without_block_weights() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);

    for radius in [1_u32, 2, 4, 8] {
        let grid = fine_motion_ctx(1920, 1080, radius, align);
        let sizes = stabilise_buffer_sizes(1920, 1080, 1, radius, &grid);

        let names: Vec<&str> = sizes.iter().map(|&(name, _)| name).collect();
        assert_eq!(
            names,
            vec![
                "stabiliser denoised ring",
                "stabiliser saved vectors",
                "stabiliser saved confidence",
                "stabiliser output",
            ],
            "R={radius} buffer names"
        );
        assert!(
            check_u32_indexable(&sizes).is_ok(),
            "1080p R={radius} FIR stabiliser buffers must stay u32-indexable"
        );
    }
}

#[test]
fn stabiliser_state_off_centre_and_short_stream_pairing() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 32_u32;
    let height = 24_u32;
    let radius = 2_u32;
    let ring_frames = 2 * radius + 1;
    let neighbours = 2 * radius;
    let grid = fine_motion_ctx(width, height, radius, align);
    let mv_stride = grid.mv_stride();
    let conf_stride = grid.conf_stride();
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

    let mut stabiliser = Stabiliser::new(
        &client,
        StabilizeStrength::HIGH,
        StabilizeSmoothing::OFF,
        width,
        height,
        1,
        radius,
        &grid,
    )
    .expect("build stabiliser");

    let frame_elems = (width * height) as usize;
    let zero_mv = client
        .upload(&vec![0.0_f32; (neighbours * mv_stride) as usize])
        .expect("upload zero mv");
    let high_conf = client
        .upload(&vec![1.0_f32; (neighbours * conf_stride) as usize])
        .expect("upload high conf");

    // Off-centre clip start at frame 0: FrameFront supplies [1, 2, 3, 4], where lags +3 and +4 are
    // out of radius (> 2) and must be filtered to u32::MAX, while duplicate neighbours are deduplicated.
    // Also test short stream N=3 (frames 0, 1, 2) with per-slot saved_sigma isolation.
    let f0 = vec![0.40_f32; frame_elems];
    let f1 = vec![0.40_f32 + 0.5 / 255.0; frame_elems];
    let f2 = vec![0.40_f32 + 1.0 / 255.0; frame_elems];
    let f0_gpu = client.upload(&f0).expect("upload f0");
    let f1_gpu = client.upload(&f1).expect("upload f1");
    let f2_gpu = client.upload(&f2).expect("upload f2");

    // Frame 0 with off-centre [1, 2, 3, 4] and duplicate 1: only slots 1 and 2 are in-radius & unique.
    stabiliser
        .save_fields(&client, 0, &zero_mv, &high_conf, &[1, 1, 2, 3], 0.0)
        .expect("save frame 0");
    stabiliser
        .save_fields(&client, 1, &zero_mv, &high_conf, &[0, 2, 2, 2], 2.0 / 255.0)
        .expect("save frame 1");
    stabiliser
        .save_fields(&client, 2, &zero_mv, &high_conf, &[0, 1, 2, 2], 4.0 / 255.0)
        .expect("save frame 2");

    stabiliser.push_denoised(&client, 0, &f0_gpu).expect("push f0");
    assert!(!stabiliser.can_emit());
    assert_eq!(stabiliser.pending_len(), 1);
    stabiliser.push_denoised(&client, 1, &f1_gpu).expect("push f1");
    assert!(!stabiliser.can_emit());
    stabiliser.push_denoised(&client, 2, &f2_gpu).expect("push f2");
    assert!(stabiliser.can_emit());
    assert_eq!(stabiliser.pending_len(), 3);

    // Emit frame 0: expects active neighbour slots [1, u32::MAX, 2, u32::MAX].
    let (id0, out0_gpu) = stabiliser
        .stabilise_next(&client)
        .expect("stabilise 0")
        .expect("frame 0 emitted");
    assert_eq!(id0, 0);
    let out0: Vec<f32> = client.read(&out0_gpu).expect("read out0");

    let mut ring_host = vec![0.0_f32; ring_frames as usize * frame_elems];
    ring_host[0..frame_elems].copy_from_slice(&f0);
    ring_host[frame_elems..2 * frame_elems].copy_from_slice(&f1);
    ring_host[2 * frame_elems..3 * frame_elems].copy_from_slice(&f2);
    let mv_host = vec![0.0_f32; (neighbours * mv_stride) as usize];
    let conf_host = vec![1.0_f32; (neighbours * conf_stride) as usize];
    let exp0 = cpu_stabilise_fir(
        &geom,
        StabilizeStrength::HIGH.preset(),
        StabilizeSmoothing::OFF,
        0.0,
        0,
        &ring_host,
        &mv_host,
        &conf_host,
        &[1, u32::MAX, 2, u32::MAX],
    );
    let diff0 = out0
        .iter()
        .zip(exp0.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        diff0 < 1e-5,
        "off-centre deduplicated frame 0 mismatch: max_abs_diff={diff0}"
    );

    // Reset clears ready queue and resident range cleanly; priming frame is not queued for emission.
    stabiliser.reset();
    assert_eq!(stabiliser.pending_len(), 0);
    assert!(!stabiliser.can_emit());
    assert!(
        stabiliser
            .stabilise_next(&client)
            .expect("empty stabilise")
            .is_none()
    );

    stabiliser
        .push_priming_denoised(&client, 0, &f0_gpu)
        .expect("push priming");
    assert_eq!(stabiliser.pending_len(), 0);

    // 1-frame clip (only frame 1 pushed, all neighbours absent/self) -> bit-exact passthrough.
    stabiliser.reset();
    stabiliser
        .save_fields(&client, 0, &zero_mv, &high_conf, &[0, 0, 0, 0], 0.0)
        .expect("save single");
    stabiliser
        .push_denoised(&client, 0, &f0_gpu)
        .expect("push single");
    let (single_id, single_gpu) = stabiliser
        .stabilise_next(&client)
        .expect("stabilise single")
        .expect("single emitted");
    assert_eq!(single_id, 0);
    let single_out: Vec<f32> = client.read(&single_gpu).expect("read single");
    assert_eq!(single_out, f0, "1-frame clip must passthrough bit-identically");
}

#[test]
fn stabiliser_ring_wraps_cleanly_without_overwriting_live_slots() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 32_u32;
    let height = 24_u32;

    for radius in [2_u32, 4_u32] {
        let ring_frames = 2 * radius + 1;
        let neighbours = 2 * radius;
        let grid = fine_motion_ctx(width, height, radius, align);
        let mv_stride = grid.mv_stride();
        let conf_stride = grid.conf_stride();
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
        let preset = StabilizeStrength::MEDIUM.preset();
        let mut stabiliser = Stabiliser::new(
            &client,
            StabilizeStrength::MEDIUM,
            StabilizeSmoothing::OFF,
            width,
            height,
            1,
            radius,
            &grid,
        )
        .expect("build stabiliser");

        let total_frames = (3 * ring_frames) as usize;
        let frame_elems = (width * height) as usize;
        let mv_host = vec![0.0_f32; (neighbours * mv_stride) as usize];
        let conf_host = vec![0.95_f32; (neighbours * conf_stride) as usize];
        let mv_gpu = client.upload(&mv_host).expect("upload mv");
        let conf_gpu = client.upload(&conf_host).expect("upload conf");

        let host_frames: Vec<Vec<f32>> = (0..total_frames)
            .map(|t| {
                let offset = ((t % 5) as f32 - 2.0) * (0.4 / 255.0);
                vec![0.45 + offset; frame_elems]
            })
            .collect();

        // Simulate exact Nl4dDenoiser cadence:
        // At step t, save_fields(t) runs; once t >= R, denoised frame D(t - R) completes and is pushed;
        // once can_emit(), S(t - 2R) emits before step t + 1 can overwrite slot (t - 2R) % ring_frames.
        let mut emitted: Vec<(u32, Vec<f32>)> = Vec::with_capacity(total_frames);
        let r = radius as usize;
        let make_nbs = |centre: usize| -> Vec<u32> {
            let lo = centre.saturating_sub(r);
            let hi = (centre + r).min(total_frames - 1);
            let mut nbs: Vec<u32> = (lo..=hi).filter(|&nb| nb != centre).map(|nb| nb as u32).collect();
            nbs.resize(neighbours as usize, centre as u32);
            nbs
        };

        for t in 0..total_frames {
            let nbs = make_nbs(t);
            let sigma = (t % 4) as f32 * (0.8 / 255.0);
            stabiliser
                .save_fields(&client, t as u32, &mv_gpu, &conf_gpu, &nbs, sigma)
                .expect("save_fields");

            if t >= r {
                let d_frame = t - r;
                let frame_gpu = client.upload(&host_frames[d_frame]).expect("upload denoised");
                stabiliser
                    .push_denoised(&client, d_frame as u32, &frame_gpu)
                    .expect("push_denoised");

                if stabiliser.can_emit() {
                    let (id, out_gpu) = stabiliser
                        .stabilise_next(&client)
                        .expect("stabilise_next")
                        .expect("ready frame");
                    emitted.push((id, client.read(&out_gpu).expect("read out")));
                }
            }
        }

        // Tail: push remaining R denoised frames and drain ready_frames.
        for (d_frame, host_frame) in host_frames.iter().enumerate().skip(total_frames - r) {
            let frame_gpu = client.upload(host_frame).expect("upload tail denoised");
            stabiliser
                .push_denoised(&client, d_frame as u32, &frame_gpu)
                .expect("push tail denoised");
            if stabiliser.can_emit() {
                let (id, out_gpu) = stabiliser
                    .stabilise_next(&client)
                    .expect("stabilise tail")
                    .expect("tail frame");
                emitted.push((id, client.read(&out_gpu).expect("read tail out")));
            }
        }

        while let Some((id, out_gpu)) = stabiliser.stabilise_next(&client).expect("drain tail") {
            emitted.push((id, client.read(&out_gpu).expect("read drain out")));
        }

        assert_eq!(emitted.len(), total_frames, "R={radius} emitted count");
        for (t, (id, actual)) in emitted.iter().enumerate() {
            assert_eq!(*id, t as u32, "R={radius} emitted order");
            let mut ring_host = vec![0.0_f32; ring_frames as usize * frame_elems];
            let lo = t.saturating_sub(r);
            let hi = (t + r).min(total_frames - 1);
            for (frame_idx, host_frame) in host_frames.iter().enumerate().take(hi + 1).skip(lo) {
                let slot = frame_idx % ring_frames as usize;
                ring_host[slot * frame_elems..(slot + 1) * frame_elems].copy_from_slice(host_frame);
            }
            let nbs = make_nbs(t);
            let slots: Vec<u32> = nbs
                .iter()
                .map(|&nb| {
                    if nb != t as u32 && nb.abs_diff(t as u32) <= radius {
                        nb % ring_frames
                    } else {
                        u32::MAX
                    }
                })
                .collect();
            let sigma = (t % 4) as f32 * (0.8 / 255.0);
            let expected = cpu_stabilise_fir(
                &geom,
                preset,
                StabilizeSmoothing::OFF,
                sigma,
                (t as u32) % ring_frames,
                &ring_host,
                &mv_host,
                &conf_host,
                &slots,
            );
            let max_diff = expected
                .iter()
                .zip(actual.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "R={radius} frame {t} ring-wrap mismatch: max_abs_diff={max_diff}"
            );
        }
    }
}

#[test]
fn stabiliser_state_forwards_nonzero_smoothing_to_fir_kernel() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 32_u32;
    let height = 32_u32;
    let radius = 1_u32;
    let ring_frames = 2 * radius + 1;
    let neighbours = 2 * radius;
    let grid = fine_motion_ctx(width, height, radius, align);
    let mv_stride = grid.mv_stride();
    let conf_stride = grid.conf_stride();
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
    let mut centre = vec![0.0_f32; frame_elems];
    let mut nb = vec![0.0_f32; frame_elems];
    let delta = 3.0 / 255.0;
    for row in 0..height {
        let sign = if (row % 16) < 8 { 1.0_f32 } else { -1.0_f32 };
        let stripe = if (row & 1) == 0 { 0.40_f32 } else { 0.60_f32 };
        for col in 0..width {
            let idx = (row * width + col) as usize;
            centre[idx] = stripe;
            nb[idx] = (stripe + sign * delta).clamp(0.0, 1.0);
        }
    }

    let mut mv_host = vec![0.0_f32; (neighbours * mv_stride) as usize];
    for nb_k in 0..neighbours as usize {
        let base = nb_k * mv_stride as usize;
        for block in 0..(grid.blocks_x * grid.blocks_y) as usize {
            mv_host[base + block * 2] = 0.5;
        }
    }

    let conf_host = vec![0.45_f32; (neighbours * conf_stride) as usize];
    let sigma_est = 1.12 / 255.0;

    let mv_gpu = client.upload(&mv_host).expect("upload mv");
    let conf_gpu = client.upload(&conf_host).expect("upload conf");
    let nb_gpu = client.upload(&nb).expect("upload nb");
    let centre_gpu = client.upload(&centre).expect("upload centre");

    let run_with = |smoothing: StabilizeSmoothing| -> Vec<f32> {
        let mut stabiliser = Stabiliser::new(
            &client,
            StabilizeStrength::MEDIUM,
            smoothing,
            width,
            height,
            1,
            radius,
            &grid,
        )
        .expect("build stabiliser");

        stabiliser
            .save_fields(&client, 0, &mv_gpu, &conf_gpu, &[1, 1], sigma_est)
            .expect("save frame 0");
        stabiliser
            .save_fields(&client, 1, &mv_gpu, &conf_gpu, &[0, 2], sigma_est)
            .expect("save frame 1");
        stabiliser
            .save_fields(&client, 2, &mv_gpu, &conf_gpu, &[1, 1], sigma_est)
            .expect("save frame 2");

        stabiliser.push_denoised(&client, 0, &nb_gpu).expect("push 0");
        stabiliser.push_denoised(&client, 1, &centre_gpu).expect("push 1");
        stabiliser.push_denoised(&client, 2, &nb_gpu).expect("push 2");

        let _ = stabiliser.stabilise_next(&client).expect("emit 0");
        let (frame_id, out_gpu) = stabiliser
            .stabilise_next(&client)
            .expect("emit 1")
            .expect("frame 1");
        assert_eq!(frame_id, 1);

        client.read(&out_gpu).expect("read out")
    };

    let smoothing_mid = StabilizeSmoothing::new(5).expect("level 5");
    let out_off = run_with(StabilizeSmoothing::OFF);
    let out_mid = run_with(smoothing_mid);

    let mut ring_host = vec![0.0_f32; ring_frames as usize * frame_elems];
    ring_host[0..frame_elems].copy_from_slice(&nb);
    ring_host[frame_elems..2 * frame_elems].copy_from_slice(&centre);
    ring_host[2 * frame_elems..3 * frame_elems].copy_from_slice(&nb);
    let expected_mid = cpu_stabilise_fir(
        &geom,
        StabilizeStrength::MEDIUM.preset(),
        smoothing_mid,
        sigma_est,
        1,
        &ring_host,
        &mv_host,
        &conf_host,
        &[0, 2],
    );

    let max_diff = expected_mid
        .iter()
        .zip(out_mid.iter())
        .map(|(exp, act)| (exp - act).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "Stabiliser::new smoothing=5 must match CPU reference: max_diff={max_diff}"
    );

    let probe = (4 * width + 8) as usize;
    assert!(
        (out_mid[probe] - centre[probe]).abs() > (out_off[probe] - centre[probe]).abs() + 1e-4,
        "smoothing=5 must blend more strongly than OFF on moving texture: mid={}, off={}, centre={}",
        out_mid[probe],
        out_off[probe],
        centre[probe]
    );
}

#[test]
fn delay_ring_buffer_sizes_counts_single_frame_slot_and_handles_overflow() {
    let sizes = delay_ring_buffer_sizes(1920, 1080, 2);
    assert_eq!(sizes.len(), 1);
    assert_eq!(sizes[0].0, "stabiliser delay slot");
    assert_eq!(sizes[0].1, Some(1920_u64 * 1080 * 2));

    let overflow = delay_ring_buffer_sizes(u32::MAX, u32::MAX, 2);
    assert_eq!(overflow[0].0, "stabiliser delay slot");
    assert_eq!(overflow[0].1, None);
    assert!(
        check_u32_indexable(&overflow).is_err(),
        "overflowing element count must fail u32 indexability"
    );
}

#[test]
fn denoised_delay_ring_holds_r_plus_1_frames_in_fifo_order_and_resets() {
    let client = test_gpu_client();
    let width = 16_u32;
    let height = 12_u32;
    let channels = 2_u32;
    let radius = 2_u32;
    let frame_elems = (width * height * channels) as usize;

    let mut ring =
        DenoisedDelayRing::new(&client, width, height, channels, radius).expect("build delay ring");

    let host_frames: Vec<Vec<f32>> = (0..10_usize)
        .map(|index| {
            (0..frame_elems)
                .map(|elem| (index as f32) * 0.05 + (elem % 7) as f32 * 0.01)
                .collect()
        })
        .collect();

    let mut emitted = Vec::new();
    for (index, frame) in host_frames.iter().enumerate() {
        let gpu_frame = client.upload(frame).expect("upload frame");
        ring.push(&client, index as u32, &gpu_frame)
            .expect("push into delay ring");

        if index < radius as usize {
            assert!(
                !ring.can_emit(),
                "frame {index} must not emit before R + 1 frames are queued"
            );
            assert_eq!(ring.pending_len(), index + 1);
        } else {
            assert!(ring.can_emit(), "frame {index} must enable emission at R + 1");
            let (frame_id, out_gpu) = ring.pop_next().expect("pop oldest frame");
            let out: Vec<f32> = client.read(&out_gpu).expect("read popped frame");
            emitted.push((frame_id, out));
            assert_eq!(ring.pending_len(), radius as usize);
        }
    }

    while let Some((frame_id, out_gpu)) = ring.pop_next() {
        let out: Vec<f32> = client.read(&out_gpu).expect("read tail frame");
        emitted.push((frame_id, out));
    }

    assert_eq!(emitted.len(), host_frames.len());
    for (index, (frame_id, actual)) in emitted.iter().enumerate() {
        assert_eq!(*frame_id, index as u32, "FIFO order at frame {index}");
        assert_eq!(actual, &host_frames[index], "bit-exact pixels at frame {index}");
    }

    // Push partial frames, reset, and verify the ring is cleanly reusable.
    for (index, frame) in host_frames.iter().take(2).enumerate() {
        let gpu_frame = client.upload(frame).expect("upload pre-reset");
        ring.push(&client, index as u32, &gpu_frame)
            .expect("push pre-reset");
    }
    assert_eq!(ring.pending_len(), 2);

    ring.reset();
    assert_eq!(ring.pending_len(), 0);
    assert!(!ring.can_emit());
    assert!(ring.pop_next().is_none());

    let gpu_frame = client.upload(&host_frames[3]).expect("upload post-reset");
    ring.push(&client, 0, &gpu_frame).expect("push post-reset");
    let (frame_id, out_gpu) = ring.pop_next().expect("pop post-reset");
    let out: Vec<f32> = client.read(&out_gpu).expect("read post-reset");
    assert_eq!(frame_id, 0);
    assert_eq!(out, host_frames[3]);
}
