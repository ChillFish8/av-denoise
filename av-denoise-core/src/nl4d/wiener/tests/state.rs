use super::reference::cpu_wiener;
use crate::engine::align::StorageAlign;
use crate::front::check_u32_indexable;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::stabilise::{StabiliserCore, StabilizeSmoothing, StabilizeStrength};
use crate::nl4d::wiener::kernels::WienerGeometry;
use crate::nl4d::wiener::{
    SavedFieldRing,
    WienerStage,
    WienerStrength,
    saved_field_ring_buffer_sizes,
    wiener_buffer_sizes,
};
use crate::testing::test_gpu_client;

#[test]
fn wiener_and_saved_field_ring_buffer_sizes_stay_u32_indexable_and_detect_overflow() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);

    for radius in [1_u32, 2, 4, 8] {
        let grid = fine_motion_ctx(1920, 1080, radius, align);
        let wiener_sizes = wiener_buffer_sizes(1920, 1080, 1, radius, &grid);
        let names: Vec<&str> = wiener_sizes.iter().map(|&(name, _)| name).collect();
        assert_eq!(
            names,
            vec!["wiener denoised ring", "wiener filtered blocks", "wiener output"],
            "R={radius} wiener buffer names"
        );
        assert!(
            check_u32_indexable(&wiener_sizes).is_ok(),
            "1080p R={radius} wiener buffers must stay u32-indexable"
        );

        for field_ring_frames in [2 * radius + 1, 3 * radius + 1] {
            let field_sizes = saved_field_ring_buffer_sizes(
                radius,
                field_ring_frames,
                &grid,
                "post-stage saved vectors",
                "post-stage saved confidence",
            );
            assert_eq!(field_sizes[0].0, "post-stage saved vectors");
            assert_eq!(field_sizes[1].0, "post-stage saved confidence");
            assert!(
                check_u32_indexable(&field_sizes).is_ok(),
                "1080p R={radius} field_ring_frames={field_ring_frames} must stay u32-indexable"
            );
        }
    }

    // Overflow rejection on u32::MAX dimensions.
    let grid = fine_motion_ctx(16, 16, 2, align);
    let overflow_sizes = wiener_buffer_sizes(u32::MAX, u32::MAX, 2, 2, &grid);
    assert!(
        check_u32_indexable(&overflow_sizes).is_err(),
        "u32::MAX dimensions must fail u32 indexability check"
    );
}

#[test]
fn wiener_stage_off_centre_dedup_single_frame_priming_and_reset() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 24_u32;
    let height = 20_u32;
    let radius = 2_u32;
    let ring_frames = 2 * radius + 1;
    let neighbours = 2 * radius;
    let grid = fine_motion_ctx(width, height, radius, align);
    let frame_elems = (width * height) as usize;
    let geom = WienerGeometry {
        width,
        height,
        channels: 1,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        neighbours,
        mv_stride: grid.mv_stride(),
        conf_stride: grid.conf_stride(),
        ring_frames,
    };

    let mut fields = SavedFieldRing::new(&client, radius, ring_frames, &grid).expect("fields");
    let mut stage =
        WienerStage::new(&client, WienerStrength::HIGH, width, height, 1, radius, &grid).expect("stage");
    assert_eq!(fields.field_ring_frames(), ring_frames);

    let zero_mv = vec![0.0_f32; (neighbours * grid.mv_stride()) as usize];
    let high_conf = vec![1.0_f32; (neighbours * grid.conf_stride()) as usize];
    let zero_mv_gpu = client.upload(&zero_mv).expect("upload mv");
    let high_conf_gpu = client.upload(&high_conf).expect("upload conf");

    // Single-frame stream: bit-exact passthrough.
    let single_frame: Vec<f32> = (0..frame_elems).map(|idx| (idx % 251) as f32 / 255.0).collect();
    let single_gpu = client.upload(&single_frame).expect("upload single");
    fields
        .save_fields(&client, 0, &zero_mv_gpu, &high_conf_gpu, &[0, 0, 0, 0], 0.0)
        .expect("save single");
    stage.push_denoised(&client, 0, &single_gpu).expect("push single");
    assert!(!stage.can_emit());
    assert_eq!(stage.pending_len(), 1);
    let (id0, out0_gpu) = stage
        .wiener_next(&client, &fields)
        .expect("emit single")
        .expect("some");
    assert_eq!(id0, 0);
    let out0: Vec<f32> = client.read(&out0_gpu).expect("read single");
    for (idx, (&got, &want)) in out0.iter().zip(single_frame.iter()).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "single-frame pixel {idx} bit-exact"
        );
    }

    // Reset clears state cleanly.
    stage.reset();
    fields.reset();
    assert_eq!(stage.pending_len(), 0);
    assert!(stage.wiener_next(&client, &fields).expect("empty next").is_none());

    // Priming populates ring without queueing, and off-centre deduplication filters duplicates/out-of-radius.
    let f0 = vec![0.40_f32; frame_elems];
    let f1 = vec![0.40_f32 + 0.5 / 255.0; frame_elems];
    let f2 = vec![0.40_f32 + 1.0 / 255.0; frame_elems];
    let f0_gpu = client.upload(&f0).expect("f0");
    let f1_gpu = client.upload(&f1).expect("f1");
    let f2_gpu = client.upload(&f2).expect("f2");

    stage
        .push_priming_denoised(&client, 0, &f0_gpu)
        .expect("prime f0");
    assert_eq!(stage.pending_len(), 0, "priming must not queue for emission");

    fields
        .save_fields(&client, 1, &zero_mv_gpu, &high_conf_gpu, &[0, 0, 2, 4], 0.0)
        .expect("save f1");
    assert_eq!(fields.neighbour_frames(1), &[Some(0), None, Some(2), None]);

    stage.push_denoised(&client, 1, &f1_gpu).expect("push f1");
    stage.push_denoised(&client, 2, &f2_gpu).expect("push f2");
    assert_eq!(stage.pending_len(), 2);

    let (id1, out1_gpu) = stage
        .wiener_next(&client, &fields)
        .expect("emit f1")
        .expect("some");
    assert_eq!(id1, 1);
    let out1: Vec<f32> = client.read(&out1_gpu).expect("read f1");

    let mut cpu_ring = vec![0.0_f32; ring_frames as usize * frame_elems];
    cpu_ring[0..frame_elems].copy_from_slice(&f0);
    cpu_ring[frame_elems..2 * frame_elems].copy_from_slice(&f1);
    cpu_ring[2 * frame_elems..3 * frame_elems].copy_from_slice(&f2);
    let cpu_expected = cpu_wiener(
        &geom,
        WienerStrength::HIGH.preset(),
        1,
        &cpu_ring,
        &zero_mv,
        &high_conf,
        &[0, u32::MAX, 2, u32::MAX],
    );

    for (idx, (&got, &want)) in out1.iter().zip(cpu_expected.iter()).enumerate() {
        assert!(
            (got - want).abs() < 1.0e-5,
            "primed/deduped frame 1 pixel {idx}: got={got}, want={want}"
        );
    }
}

#[test]
fn wiener_stage_long_ring_wrap_matches_cpu_for_2r_plus_1_and_3r_plus_1_field_rings() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 20_u32;
    let height = 16_u32;
    let radius = 2_u32;
    let ring_frames = 2 * radius + 1;
    let neighbours = 2 * radius;
    let grid = fine_motion_ctx(width, height, radius, align);
    let frame_elems = (width * height) as usize;
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let geom = WienerGeometry {
        width,
        height,
        channels: 1,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        neighbours,
        mv_stride: grid.mv_stride(),
        conf_stride: grid.conf_stride(),
        ring_frames,
    };

    let total_frames = 4 * (3 * radius + 1) + 3; // 31 frames > 4 * (3R + 1)
    let mut all_frames = Vec::with_capacity(total_frames as usize);
    let mut all_mvs = Vec::with_capacity(total_frames as usize);
    let mut all_confs = Vec::with_capacity(total_frames as usize);
    let mut all_nb_ids = Vec::with_capacity(total_frames as usize);

    for frame_idx in 0..total_frames {
        let mut frame = vec![0.0_f32; frame_elems];
        for py in 0..height as usize {
            for px in 0..width as usize {
                let base = 0.30 + 0.01 * px as f32 + 0.008 * py as f32;
                let ripple = 0.006 * ((frame_idx as f32 * 1.3 + px as f32 * 0.5 + py as f32 * 0.7).sin());
                frame[py * width as usize + px] = (base + ripple).clamp(0.0, 1.0);
            }
        }
        all_frames.push(frame);

        let mut mv = vec![0.0_f32; (neighbours * grid.mv_stride()) as usize];
        let mut conf = vec![1.0_f32; (neighbours * grid.conf_stride()) as usize];
        for nb_k in 0..neighbours as usize {
            let vx = 0.25 * (((frame_idx as usize + nb_k) % 5) as f32 - 2.0);
            let vy = 0.20 * (((frame_idx as usize * 3 + nb_k) % 3) as f32 - 1.0);
            for blk in 0..blocks {
                mv[nb_k * grid.mv_stride() as usize + blk * 2] = vx;
                mv[nb_k * grid.mv_stride() as usize + blk * 2 + 1] = vy;
                conf[nb_k * grid.conf_stride() as usize + blk] = 0.9;
            }
        }
        all_mvs.push(mv);
        all_confs.push(conf);

        let mut nb_ids = Vec::with_capacity(neighbours as usize);
        for offset in [-2_i32, -1, 1, 2] {
            let target = (frame_idx as i32 + offset).clamp(0, total_frames as i32 - 1) as u32;
            nb_ids.push(target);
        }
        all_nb_ids.push(nb_ids);
    }

    for field_ring_frames in [2 * radius + 1, 3 * radius + 1] {
        let mut fields = SavedFieldRing::new(&client, radius, field_ring_frames, &grid).expect("fields");
        let mut stage = WienerStage::new(&client, WienerStrength::MEDIUM, width, height, 1, radius, &grid)
            .expect("stage");

        let mut emitted = Vec::with_capacity(total_frames as usize);

        for frame_idx in 0..total_frames {
            let f_gpu = client.upload(&all_frames[frame_idx as usize]).expect("upload f");
            let mv_gpu = client.upload(&all_mvs[frame_idx as usize]).expect("upload mv");
            let conf_gpu = client
                .upload(&all_confs[frame_idx as usize])
                .expect("upload conf");

            fields
                .save_fields(
                    &client,
                    frame_idx,
                    &mv_gpu,
                    &conf_gpu,
                    &all_nb_ids[frame_idx as usize],
                    0.0,
                )
                .expect("save fields");
            stage
                .push_denoised(&client, frame_idx, &f_gpu)
                .expect("push denoised");

            if stage.can_emit() {
                let (id, out_gpu) = stage.wiener_next(&client, &fields).expect("emit").expect("some");
                let out: Vec<f32> = client.read(&out_gpu).expect("read");
                emitted.push((id, out));
            }
        }

        while let Some((id, out_gpu)) = stage.wiener_next(&client, &fields).expect("tail emit") {
            let out: Vec<f32> = client.read(&out_gpu).expect("read tail");
            emitted.push((id, out));
        }

        assert_eq!(emitted.len(), total_frames as usize);
        for (expected_id, (got_id, got_out)) in emitted.into_iter().enumerate() {
            let frame_id = expected_id as u32;
            assert_eq!(got_id, frame_id, "field_ring_frames={field_ring_frames} id order");

            // Build CPU ring holding the exact frames resident when frame_id was emitted.
            let max_pushed = (frame_id + radius).min(total_frames - 1);
            let min_res = max_pushed.saturating_sub(ring_frames - 1);
            let mut cpu_ring = vec![0.0_f32; ring_frames as usize * frame_elems];
            for res_id in min_res..=max_pushed {
                let slot = (res_id % ring_frames) as usize;
                cpu_ring[slot * frame_elems..(slot + 1) * frame_elems]
                    .copy_from_slice(&all_frames[res_id as usize]);
            }

            let mut deduped = [None; 4];
            for (nb_idx, &nb_f) in all_nb_ids[frame_id as usize].iter().enumerate() {
                let in_radius = nb_f != frame_id && nb_f.abs_diff(frame_id) <= radius;
                let unique = !deduped[..nb_idx].contains(&Some(nb_f));
                if in_radius && unique {
                    deduped[nb_idx] = Some(nb_f);
                }
            }
            let mut nb_slots = [u32::MAX; 4];
            for (nb_idx, entry) in deduped.iter().enumerate() {
                if let Some(nb_f) = *entry
                    && nb_f >= min_res
                    && nb_f <= max_pushed
                {
                    nb_slots[nb_idx] = nb_f % ring_frames;
                }
            }

            let cpu_out = cpu_wiener(
                &geom,
                WienerStrength::MEDIUM.preset(),
                frame_id % ring_frames,
                &cpu_ring,
                &all_mvs[frame_id as usize],
                &all_confs[frame_id as usize],
                &nb_slots,
            );

            for (px_idx, (&got, &want)) in got_out.iter().zip(cpu_out.iter()).enumerate() {
                assert!(
                    (got - want).abs() < 1.0e-5,
                    "field_ring_frames={field_ring_frames} frame={frame_id} px={px_idx}: got={got}, want={want}"
                );
            }
        }
    }
}

#[test]
fn saved_field_ring_stores_clamps_wraps_and_resets_scene_sigma() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let radius = 2_u32;
    let neighbours = 2 * radius;
    let grid = fine_motion_ctx(20, 16, radius, align);

    let zero_mv = client
        .upload(&vec![0.0_f32; (neighbours * grid.mv_stride()) as usize])
        .expect("upload mv");
    let high_conf = client
        .upload(&vec![1.0_f32; (neighbours * grid.conf_stride()) as usize])
        .expect("upload conf");

    for field_ring_frames in [2 * radius + 1, 3 * radius + 1] {
        let mut fields = SavedFieldRing::new(&client, radius, field_ring_frames, &grid).expect("fields");

        for slot in 0..field_ring_frames {
            assert_eq!(
                fields.scene_sigma(slot).to_bits(),
                0.0_f32.to_bits(),
                "initial sigma must be zero"
            );
        }

        let total_frames = 2 * field_ring_frames + 3;
        for frame_idx in 0..total_frames {
            let sigma = (frame_idx as f32 + 1.0) / 255.0;
            fields
                .save_fields(&client, frame_idx, &zero_mv, &high_conf, &[0, 0, 0, 0], sigma)
                .expect("save sigma");
            assert_eq!(
                fields.scene_sigma(frame_idx).to_bits(),
                sigma.to_bits(),
                "field_ring_frames={field_ring_frames} frame={frame_idx} stored sigma"
            );
        }

        for frame_idx in (total_frames - field_ring_frames)..total_frames {
            let expected = (frame_idx as f32 + 1.0) / 255.0;
            assert_eq!(
                fields.scene_sigma(frame_idx).to_bits(),
                expected.to_bits(),
                "field_ring_frames={field_ring_frames} wrapped frame={frame_idx}"
            );
        }

        let sanitize_cases = [
            (0_u32, f32::NAN, 0.0_f32),
            (1, f32::INFINITY, 0.0),
            (2, f32::NEG_INFINITY, 0.0),
            (3, -0.5, 0.0),
            (4, 1.5, 1.0),
        ];
        for (frame_idx, raw_sigma, expected) in sanitize_cases {
            fields
                .save_fields(&client, frame_idx, &zero_mv, &high_conf, &[0, 0, 0, 0], raw_sigma)
                .expect("save sanitized sigma");
            assert_eq!(
                fields.scene_sigma(frame_idx).to_bits(),
                expected.to_bits(),
                "field_ring_frames={field_ring_frames} raw={raw_sigma} sanitized"
            );
        }

        fields.reset();
        for slot in 0..field_ring_frames {
            assert_eq!(
                fields.scene_sigma(slot).to_bits(),
                0.0_f32.to_bits(),
                "field_ring_frames={field_ring_frames} reset slot={slot}"
            );
        }
    }
}

#[test]
fn wiener_next_into_chained_stabiliser_matches_copy_path_bit_exact_on_non_aligned_dims() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 37_u32;
    let height = 23_u32;
    let radius = 2_u32;
    let field_ring_frames = 3 * radius + 1;
    let neighbours = 2 * radius;
    let grid = fine_motion_ctx(width, height, radius, align);
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let total_frames = 11_u32;

    for channels in [1_u32, 2] {
        let frame_elems = (width * height * channels) as usize;

        let mut fields_copy = SavedFieldRing::new(&client, radius, field_ring_frames, &grid).expect("fields");
        let mut wiener_copy = WienerStage::new(
            &client,
            WienerStrength::MEDIUM,
            width,
            height,
            channels,
            radius,
            &grid,
        )
        .expect("wiener_copy");
        let mut stab_copy = StabiliserCore::new(
            &client,
            StabilizeStrength::MEDIUM,
            StabilizeSmoothing::OFF,
            width,
            height,
            channels,
            radius,
            &grid,
        )
        .expect("stab_copy");

        let mut fields_direct =
            SavedFieldRing::new(&client, radius, field_ring_frames, &grid).expect("fields_direct");
        let mut wiener_direct = WienerStage::new_chained(
            &client,
            WienerStrength::MEDIUM,
            width,
            height,
            channels,
            radius,
            &grid,
        )
        .expect("wiener_direct");
        let mut stab_direct = StabiliserCore::new(
            &client,
            StabilizeStrength::MEDIUM,
            StabilizeSmoothing::OFF,
            width,
            height,
            channels,
            radius,
            &grid,
        )
        .expect("stab_direct");

        let mut emitted_copy = Vec::new();
        let mut emitted_direct = Vec::new();

        for frame_idx in 0..total_frames {
            let mut host_frame = vec![0.0_f32; frame_elems];
            for (elem_idx, sample) in host_frame.iter_mut().enumerate() {
                let wave = ((frame_idx as usize * 17 + elem_idx * 13) % 251) as f32 / 255.0;
                *sample = (0.15 + 0.70 * wave).clamp(0.0, 1.0);
            }
            let frame_gpu = client.upload(&host_frame).expect("upload frame");

            let mut mv = vec![0.0_f32; (neighbours * grid.mv_stride()) as usize];
            let conf = vec![0.92_f32; (neighbours * grid.conf_stride()) as usize];
            for nb_k in 0..neighbours as usize {
                let vx = 0.25 * (((frame_idx as usize + nb_k) % 5) as f32 - 2.0);
                let vy = -0.30 * (((frame_idx as usize + nb_k) % 3) as f32 - 1.0);
                for blk in 0..blocks {
                    mv[nb_k * grid.mv_stride() as usize + blk * 2] = vx;
                    mv[nb_k * grid.mv_stride() as usize + blk * 2 + 1] = vy;
                }
            }
            let mv_gpu = client.upload(&mv).expect("upload mv");
            let conf_gpu = client.upload(&conf).expect("upload conf");

            let nb_ids: Vec<u32> = [-2_i32, -1, 1, 2]
                .into_iter()
                .map(|off| (frame_idx as i32 + off).clamp(0, total_frames as i32 - 1) as u32)
                .collect();

            fields_copy
                .save_fields(&client, frame_idx, &mv_gpu, &conf_gpu, &nb_ids, 0.0)
                .expect("save copy");
            fields_direct
                .save_fields(&client, frame_idx, &mv_gpu, &conf_gpu, &nb_ids, 0.0)
                .expect("save direct");

            wiener_copy
                .push_denoised(&client, frame_idx, &frame_gpu)
                .expect("push copy");
            wiener_direct
                .push_denoised(&client, frame_idx, &frame_gpu)
                .expect("push direct");

            if wiener_copy.can_emit() {
                let (id, out) = wiener_copy
                    .wiener_next(&client, &fields_copy)
                    .expect("wiener copy")
                    .expect("some");
                stab_copy
                    .push_denoised(&client, id, &out)
                    .expect("stab push copy");
            }
            if wiener_direct.can_emit() {
                let next_id = wiener_direct.peek_next_frame().expect("peek direct");
                let offset = stab_direct.slot_offset_elems(next_id);
                let emitted_id = wiener_direct
                    .wiener_next_into(&client, &fields_direct, stab_direct.frames_buffer(), offset)
                    .expect("wiener_next_into")
                    .expect("some");
                assert_eq!(emitted_id, next_id);
                stab_direct.mark_resident(emitted_id, true);
            }

            if stab_copy.can_emit() {
                let (id, out) = stab_copy
                    .stabilise_next(&client, &fields_copy)
                    .expect("stab copy")
                    .expect("some");
                emitted_copy.push((id, client.read::<f32>(&out).expect("read copy")));
            }
            if stab_direct.can_emit() {
                let (id, out) = stab_direct
                    .stabilise_next(&client, &fields_direct)
                    .expect("stab direct")
                    .expect("some");
                emitted_direct.push((id, client.read::<f32>(&out).expect("read direct")));
            }
        }

        while wiener_copy.pending_len() > 0 {
            let (id, out) = wiener_copy
                .wiener_next(&client, &fields_copy)
                .expect("tail wiener copy")
                .expect("some");
            stab_copy
                .push_denoised(&client, id, &out)
                .expect("tail stab push copy");
            if stab_copy.can_emit() {
                let (sid, sout) = stab_copy
                    .stabilise_next(&client, &fields_copy)
                    .expect("tail stab copy")
                    .expect("some");
                emitted_copy.push((sid, client.read::<f32>(&sout).expect("read tail copy")));
            }
        }
        while wiener_direct.pending_len() > 0 {
            let next_id = wiener_direct.peek_next_frame().expect("tail peek direct");
            let offset = stab_direct.slot_offset_elems(next_id);
            let emitted_id = wiener_direct
                .wiener_next_into(&client, &fields_direct, stab_direct.frames_buffer(), offset)
                .expect("tail wiener_next_into")
                .expect("some");
            assert_eq!(emitted_id, next_id);
            stab_direct.mark_resident(emitted_id, true);
            if stab_direct.can_emit() {
                let (sid, sout) = stab_direct
                    .stabilise_next(&client, &fields_direct)
                    .expect("tail stab direct")
                    .expect("some");
                emitted_direct.push((sid, client.read::<f32>(&sout).expect("read tail direct")));
            }
        }

        while let Some((sid, sout)) = stab_copy
            .stabilise_next(&client, &fields_copy)
            .expect("drain copy")
        {
            emitted_copy.push((sid, client.read::<f32>(&sout).expect("read drain copy")));
        }
        while let Some((sid, sout)) = stab_direct
            .stabilise_next(&client, &fields_direct)
            .expect("drain direct")
        {
            emitted_direct.push((sid, client.read::<f32>(&sout).expect("read drain direct")));
        }

        assert_eq!(emitted_copy.len(), total_frames as usize);
        assert_eq!(emitted_direct.len(), total_frames as usize);
        for ((id_c, frame_c), (id_d, frame_d)) in emitted_copy.iter().zip(emitted_direct.iter()) {
            assert_eq!(id_c, id_d, "ch={channels}: emitted frame IDs must match");
            assert_eq!(
                frame_c.len(),
                frame_d.len(),
                "ch={channels}: frame {id_c} length mismatch"
            );
            for (px_idx, (&copy_val, &direct_val)) in frame_c.iter().zip(frame_d.iter()).enumerate() {
                assert_eq!(
                    copy_val.to_bits(),
                    direct_val.to_bits(),
                    "ch={channels}: frame {id_c} px {px_idx} zero-copy must be bit-identical"
                );
            }
        }
    }
}
