use super::reference::{cpu_stabilise_iir, synthetic_frame};
use crate::engine::align::StorageAlign;
use crate::motion::flow::constants::{PAIR_FLAG_CUT, PAIR_FLAG_REPEAT};
use crate::motion::flow::ring::BackwardFlow;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::stabilise::kernels::StabiliseIirGeometry;
use crate::nl4d::stabilise::{Stabiliser, StabilizeStrength, stabilise_buffer_sizes};
use crate::testing::test_gpu_client;

#[test]
fn stabilise_buffer_sizes_omits_denoised_ring_and_block_weights() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 1920_u32;
    let height = 1080_u32;
    let channels = 1_u32;
    let temporal_radius = 8_u32;
    let grid = fine_motion_ctx(width, height, 0, align);

    let sizes = stabilise_buffer_sizes(width, height, channels, temporal_radius, &grid);
    let names: Vec<&str> = sizes.iter().map(|(name, _)| *name).collect();
    assert_eq!(
        names,
        vec![
            "stabiliser output",
            "stabiliser saved backward flow",
            "stabiliser saved backward confidence",
            "stabiliser saved pair flags",
        ],
        "buffer size list must contain only IIR output and saved backward-flow ring"
    );

    let total_elems: u64 = sizes
        .iter()
        .map(|(name, len)| len.unwrap_or_else(|| panic!("overflow for {name}")))
        .sum();
    let ring_frames = u64::from(2 * temporal_radius + 1);
    let neighbours = u64::from(2 * temporal_radius);
    let frame_elems = u64::from(width) * u64::from(height) * u64::from(channels);
    let blocks = u64::from(grid.blocks_x) * u64::from(grid.blocks_y);
    let old_fir_total_elems = ring_frames * frame_elems
        + ring_frames * neighbours * u64::from(grid.mv_stride())
        + ring_frames * neighbours * u64::from(grid.conf_stride())
        + neighbours * blocks
        + frame_elems;
    assert!(
        total_elems * 10 < old_fir_total_elems,
        "IIR total elements ({total_elems}) should be < 10% of old FIR buffers ({old_fir_total_elems})"
    );
}

#[test]
fn saved_flow_slots_respect_storage_alignment_and_ping_pong() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 37_u32;
    let height = 29_u32;
    let temporal_radius = 2_u32;
    let ring_frames = 2 * temporal_radius + 1;
    let grid = fine_motion_ctx(width, height, 0, align);
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let preset = StabilizeStrength::Medium.preset();

    for channels in [1_u32, 2_u32] {
        let mut stabiliser = Stabiliser::new(
            &client,
            StabilizeStrength::Medium,
            width,
            height,
            channels,
            temporal_radius,
            &grid,
        )
        .expect("create stabiliser");

        let geom = StabiliseIirGeometry {
            width,
            height,
            channels,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
        };

        let mut cpu_history = vec![0.0_f32; (width * height * channels) as usize];
        let sigmas = [0.0_f32, 3.0 / 255.0, 6.0 / 255.0, 9.0 / 255.0, 12.0 / 255.0];
        let mut slot_flows = Vec::with_capacity(ring_frames as usize);
        let mut slot_confs = Vec::with_capacity(ring_frames as usize);

        // Pre-populate all ring slots before emitting to verify per-slot sigma isolation.
        for slot in 0..ring_frames {
            let mut flow_host = vec![0.0_f32; (grid.mv_field_bytes_per_neighbour() / 4) as usize];
            let mut conf_host = vec![0.0_f32; (grid.confidence_bytes_per_neighbour() / 4) as usize];
            for block_idx in 0..blocks {
                flow_host[block_idx * 2] = 0.25 * (slot as f32 - 2.0);
                flow_host[block_idx * 2 + 1] = -0.125 * (slot as f32);
                conf_host[block_idx] = 0.85;
            }

            let backward = BackwardFlow {
                flow: client.upload(&flow_host).expect("upload flow"),
                confidence: client.upload(&conf_host).expect("upload conf"),
                pair_flags: client.upload(&[0_u32]).expect("upload flags"),
            };

            stabiliser
                .save_backward_flow(&client, slot, &backward, sigmas[slot as usize])
                .expect("save backward flow");

            slot_flows.push(flow_host);
            slot_confs.push(conf_host);
        }

        for slot in 0..ring_frames {
            let denoised = synthetic_frame(width, height, channels, 0.2, 0.002 * (slot as f32 - 2.0));
            let denoised_gpu = client.upload(&denoised).expect("upload denoised");
            let out_gpu = stabiliser
                .stabilise_frame(&client, slot, &denoised_gpu)
                .expect("stabilise frame");
            let actual: Vec<f32> = client.read(&out_gpu).expect("read output");

            let has_history = slot > 0;
            let expected = cpu_stabilise_iir(
                &geom,
                preset,
                sigmas[slot as usize],
                has_history,
                &denoised,
                &cpu_history,
                &slot_flows[slot as usize][..blocks * 2],
                &slot_confs[slot as usize][..blocks],
                0,
            );
            cpu_history = expected.clone();

            let max_diff = expected
                .iter()
                .zip(actual.iter())
                .map(|(exp, act)| (exp - act).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "c={channels} slot={slot} ping-pong parity failed: max_abs_diff={max_diff}"
            );
        }

        // Verify reset restores has_history == false and clears saved_sigma back to 0.0.
        stabiliser.reset();
        let mut fresh = vec![0.5_f32; (width * height * channels) as usize];
        let mut second = vec![0.5_f32; (width * height * channels) as usize];
        let half_width = width / 2;
        for row in 0..height {
            for col in 0..width {
                let sign = if col < half_width { 1.0_f32 } else { -1.0_f32 };
                let delta = sign * (1.4 / 255.0);
                for lane in 0..channels {
                    let idx = ((row * width + col) * channels + lane) as usize;
                    fresh[idx] = 0.5 + delta;
                    second[idx] = 0.5 - delta;
                }
            }
        }

        let fresh_gpu = client.upload(&fresh).expect("upload fresh");
        let after_reset = stabiliser
            .stabilise_frame(&client, 0, &fresh_gpu)
            .expect("stabilise after reset");
        let actual_reset: Vec<f32> = client.read(&after_reset).expect("read after reset");
        assert_eq!(
            actual_reset, fresh,
            "c={channels} frame after reset must be bit-identical to denoised"
        );

        let second_gpu = client.upload(&second).expect("upload second");
        let after_second = stabiliser
            .stabilise_frame(&client, 4, &second_gpu)
            .expect("stabilise second on slot 4");
        let actual_second: Vec<f32> = client.read(&after_second).expect("read second");

        let expected_zero_sigma = cpu_stabilise_iir(
            &geom,
            preset,
            0.0,
            true,
            &second,
            &fresh,
            &slot_flows[4][..blocks * 2],
            &slot_confs[4][..blocks],
            0,
        );
        let expected_stale_sigma = cpu_stabilise_iir(
            &geom,
            preset,
            12.0 / 255.0,
            true,
            &second,
            &fresh,
            &slot_flows[4][..blocks * 2],
            &slot_confs[4][..blocks],
            0,
        );
        let max_zero_diff = expected_zero_sigma
            .iter()
            .zip(actual_second.iter())
            .map(|(exp, act)| (exp - act).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_zero_diff < 1e-5,
            "c={channels} slot 4 after reset must use sigma=0.0, max_abs_diff={max_zero_diff}"
        );
        let max_stale_diff = expected_stale_sigma
            .iter()
            .zip(actual_second.iter())
            .map(|(exp, act)| (exp - act).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_stale_diff > 1e-4,
            "c={channels} slot 4 after reset must not retain pre-reset sigma=12/255, diff={max_stale_diff}"
        );
    }
}

#[test]
fn stabiliser_cut_and_repeat_flags_propagate_through_saved_ring() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 32_u32;
    let height = 32_u32;
    let channels = 1_u32;
    let temporal_radius = 2_u32;
    let grid = fine_motion_ctx(width, height, 0, align);
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let preset = StabilizeStrength::High.preset();
    let geom = StabiliseIirGeometry {
        width,
        height,
        channels,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
    };

    let mut stabiliser = Stabiliser::new(
        &client,
        StabilizeStrength::High,
        width,
        height,
        channels,
        temporal_radius,
        &grid,
    )
    .expect("create stabiliser");

    let frames: Vec<Vec<f32>> = (0..5)
        .map(|idx| {
            let phase = if idx >= 3 { 1.7 } else { 0.2 };
            synthetic_frame(width, height, channels, phase, 0.002 * (idx as f32 - 1.0))
        })
        .collect();

    let flags_seq = [0_u32, 0, PAIR_FLAG_REPEAT, PAIR_FLAG_CUT, 0];
    let mut prev_output = Vec::new();

    for (idx, (&flags, frame)) in flags_seq.iter().zip(frames.iter()).enumerate() {
        let slot = idx as u32;
        let mut flow_host = vec![0.0_f32; (grid.mv_field_bytes_per_neighbour() / 4) as usize];
        let mut conf_host = vec![0.95_f32; (grid.confidence_bytes_per_neighbour() / 4) as usize];
        if flags == PAIR_FLAG_REPEAT {
            // Bogus large MV and zero confidence should be ignored when PAIR_FLAG_REPEAT is set.
            for block_idx in 0..blocks {
                flow_host[block_idx * 2] = 12.0;
                flow_host[block_idx * 2 + 1] = -9.0;
                conf_host[block_idx] = 0.0;
            }
        }

        let backward = BackwardFlow {
            flow: client.upload(&flow_host).expect("upload flow"),
            confidence: client.upload(&conf_host).expect("upload conf"),
            pair_flags: client.upload(&[flags]).expect("upload flags"),
        };
        stabiliser
            .save_backward_flow(&client, slot, &backward, 0.0)
            .expect("save backward flow");

        let denoised_gpu = client.upload(frame).expect("upload denoised");
        let out_gpu = stabiliser
            .stabilise_frame(&client, slot, &denoised_gpu)
            .expect("stabilise frame");
        let actual: Vec<f32> = client.read(&out_gpu).expect("read output");

        if flags == PAIR_FLAG_CUT {
            assert_eq!(
                actual, *frame,
                "frame {idx} with PAIR_FLAG_CUT must be bit-identical to denoised"
            );
        } else if flags == PAIR_FLAG_REPEAT {
            let zero_flow = vec![0.0_f32; blocks * 2];
            let ones_conf = vec![1.0_f32; blocks];
            let expected = cpu_stabilise_iir(
                &geom,
                preset,
                0.0,
                true,
                frame,
                &prev_output,
                &zero_flow,
                &ones_conf,
                0,
            );
            let max_diff = expected
                .iter()
                .zip(actual.iter())
                .map(|(exp, act)| (exp - act).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "frame {idx} with PAIR_FLAG_REPEAT must match 1-tap (0, 0) blend, diff={max_diff}"
            );
        }

        prev_output = actual;
    }
}
