use super::helpers::{
    C_MIN,
    LAMBDA_HT,
    RAMP_HEIGHT,
    RAMP_WIDTH,
    SIGMA,
    SPATIAL_RADIUS,
    make_client,
    psnr,
    ramp_clip,
    ramp_params,
    static_clip_params,
    textured_base,
};
use crate::bench_api::HostIo;
use crate::collab::aggregate::{CollabAccumulators, CollabFrame};
use crate::collab::constants::{
    ACCUM_SCALE,
    CollabVariant,
    cross_frame_accum_scale,
    dct_noise_profile,
    kaiser_window,
    weight_scale,
};
use crate::collab::fused::CollabFusedLaunch;
use crate::collab::geometry::ref_count;
use crate::collab::{CollabClientExt, MAX_TEMPORAL_RADIUS, grid_frames, nan_cell_map};
use crate::engine::SampleFormat;
use crate::front::{FrameFront, FrontParams, lookahead_frames};
use crate::gpu::{GpuClient, WORD_BYTES};
use crate::nl4d::{Nl4dDenoiser, Nl4dParams};
use crate::nlmeans::tests::helpers::noisy_field_over;
use crate::nlmeans::{ChannelMode, NlmParams};
use crate::noise::DerivedValues;

#[test]
fn denoises_a_static_noisy_clip() {
    let client = make_client();
    let (width, height) = (64u32, 64u32);
    let radius = 2u32;
    let base = textured_base(width, height);
    let frame_count = 9usize;

    let noisy_frames: Vec<Vec<f32>> = (0..frame_count as u32)
        .map(|seed| noisy_field_over(&base, width, height, SIGMA, seed))
        .collect();

    let params = static_clip_params(radius);
    let mut denoiser = Nl4dDenoiser::new(&client, params, width, height).expect("construction failed");

    let mut outputs: Vec<Vec<f32>> = Vec::new();
    for frame in &noisy_frames {
        denoiser.push_frame(frame);
        if let Some(frame) = denoiser.denoise().expect("denoise failed") {
            outputs.push(frame);
        }
    }

    denoiser
        .flush(|frame| {
            let values = frame.to_vec();
            outputs.push(values);
        })
        .expect("flush failed");

    assert_eq!(
        outputs.len(),
        frame_count,
        "expected one emitted frame per pushed frame"
    );

    for (i, output) in outputs.iter().enumerate() {
        let noisy_psnr = psnr(&noisy_frames[i], &base);
        let out_psnr = psnr(output, &base);
        assert!(
            out_psnr > noisy_psnr + 6.0,
            "frame {i}: expected at least a 6 dB PSNR improvement over the noisy input, got \
             noisy={noisy_psnr:.4} dB denoised={out_psnr:.4} dB"
        );
    }
}

/// The widest radii the parameter ranges allow come closest to overflowing the `i32` cross-frame
/// accumulator, so they must still denoise cleanly.
#[test]
fn denoises_at_the_widest_spatial_and_temporal_radius() {
    let client = make_client();
    let (width, height) = (64u32, 64u32);
    let radius = MAX_TEMPORAL_RADIUS;
    let base = textured_base(width, height);
    let frame_count = 3usize;

    let noisy_frames: Vec<Vec<f32>> = (0..frame_count as u32)
        .map(|seed| noisy_field_over(&base, width, height, SIGMA, seed))
        .collect();

    let clip_params = static_clip_params(radius);
    let params = Nl4dParams {
        spatial_radius: 16,
        ..clip_params
    };
    let mut denoiser = Nl4dDenoiser::new(&client, params, width, height).expect("construction failed");

    let mut outputs: Vec<Vec<f32>> = Vec::new();
    for frame in &noisy_frames {
        denoiser.push_frame(frame);
        if let Some(frame) = denoiser.denoise().expect("denoise failed") {
            outputs.push(frame);
        }
    }

    denoiser
        .flush(|frame| {
            let values = frame.to_vec();
            outputs.push(values);
        })
        .expect("flush failed");

    assert_eq!(
        outputs.len(),
        frame_count,
        "expected one emitted frame per pushed frame"
    );

    for (i, output) in outputs.iter().enumerate() {
        // An overflow wraps the accumulator into non-finite output, so checking finiteness first
        // gives a clearer failure than the PSNR comparison.
        assert!(
            output.iter().all(|value| value.is_finite()),
            "frame {i}: output contains non-finite values, a symptom of the accumulator \
             overflow this test guards against"
        );

        let noisy_psnr = psnr(&noisy_frames[i], &base);
        let out_psnr = psnr(output, &base);
        assert!(
            out_psnr > noisy_psnr,
            "frame {i}: expected a PSNR improvement over the noisy input at spatial_radius=16, \
             temporal_radius={radius}, got noisy={noisy_psnr:.4} dB denoised={out_psnr:.4} dB"
        );
    }
}

/// Guards the whole-ring accumulator zero against the 65,535 workgroup limit on a single 1D
/// dispatch.
///
/// A rejected dispatch leaves the ring holding `client.empty` memory instead of zero, which
/// normalises into wildly wrong output. `1024 * 1024` at a 17-frame ring needs 69,632 workgroups
/// at 256 threads each. 1080p luma at `temporal_radius = 4` needs 72,900 workgroups. The frame
/// count runs the ring past a second full lap, so this also guards slot reuse.
#[test]
fn survives_a_ring_size_that_would_overflow_a_single_zero_dispatch() {
    let client = make_client();
    let (width, height) = (1024u32, 1024u32);
    let radius = MAX_TEMPORAL_RADIUS;
    let base = textured_base(width, height);
    let total_frames = 1 + 2 * radius;
    let frame_count = (2 * total_frames + 3) as usize;

    let noisy_frames: Vec<Vec<f32>> = (0..frame_count as u32)
        .map(|seed| noisy_field_over(&base, width, height, SIGMA, seed))
        .collect();

    // A narrow search keeps the test's time on the ring size under test.
    let clip_params = static_clip_params(radius);
    let params = Nl4dParams {
        spatial_radius: 2,
        ..clip_params
    };
    let mut denoiser = Nl4dDenoiser::new(&client, params, width, height).expect("construction failed");

    let mut outputs: Vec<Vec<f32>> = Vec::new();
    for frame in &noisy_frames {
        denoiser.push_frame(frame);
        if let Some(frame) = denoiser.denoise().expect("denoise failed") {
            outputs.push(frame);
        }
    }

    denoiser
        .flush(|frame| {
            let values = frame.to_vec();
            outputs.push(values);
        })
        .expect("flush failed");

    assert_eq!(
        outputs.len(),
        frame_count,
        "expected one emitted frame per pushed frame"
    );

    for (i, output) in outputs.iter().enumerate() {
        assert!(
            output.iter().all(|value| value.is_finite()),
            "frame {i}: output contains non-finite values, a symptom of the pass-0 dispatch \
             this test guards against leaving the accumulator ring unzeroed"
        );

        let noisy_psnr = psnr(&noisy_frames[i], &base);
        let out_psnr = psnr(output, &base);
        assert!(
            out_psnr > noisy_psnr,
            "frame {i}: expected a PSNR improvement over the noisy input, got noisy={noisy_psnr:.4} dB \
             denoised={out_psnr:.4} dB; a worse-than-noisy result is what leftover garbage in the \
             accumulator ring looks like once collab_normalise divides through it"
        );
    }
}

/// Each pass must centre on the ring slot of the frame the caller means.
///
/// Only one frame carries a large flat marker block. A pass centred on a different slot would
/// have none of the marker's patches as references, so the marker would fade from its frame's
/// output. A flat block cannot be removed by ordinary shrinkage, and the check uses a wide margin
/// so filtering noise does not trip it.
#[test]
fn output_carries_its_own_frames_marker_no_other_frame_has() {
    let client = make_client();
    let (width, height) = (64u32, 64u32);
    let radius = 2u32;
    let base = textured_base(width, height);

    // `textured_base` never exceeds 0.65, so a marker at 0.92 is unambiguous against it.
    const MARKER: f32 = 0.92;
    const MARKER_X0: u32 = 24;
    const MARKER_Y0: u32 = 24;
    const MARKER_SIZE: u32 = 24;
    // Read only the block's interior, so blending at its edges cannot explain a low reading.
    const INTERIOR_MARGIN: u32 = 8;

    let mut marker_clean = base.clone();
    for y in MARKER_Y0..MARKER_Y0 + MARKER_SIZE {
        for x in MARKER_X0..MARKER_X0 + MARKER_SIZE {
            marker_clean[(y * width + x) as usize] = MARKER;
        }
    }

    // The pass centred on frame `f` runs once `f + radius + 1` frames are pushed, and frame
    // `radius` emits `radius` passes after its own, so `3 * radius + 1` pushes reach it without
    // `flush`.
    let marker_frame = radius;
    let frame_count = 3 * radius + 1;
    let frames: Vec<Vec<f32>> = (0..frame_count)
        .map(|seed| {
            let content = if seed == marker_frame {
                &marker_clean
            } else {
                &base
            };
            noisy_field_over(content, width, height, SIGMA, seed)
        })
        .collect();

    let params = static_clip_params(radius);
    let mut denoiser = Nl4dDenoiser::new(&client, params, width, height).expect("construction failed");
    let mut outputs: Vec<Vec<f32>> = Vec::new();
    for frame in &frames {
        denoiser.push_frame(frame);
        if let Some(frame) = denoiser.denoise().expect("denoise failed") {
            outputs.push(frame);
        }
    }

    // Outputs emit in frame order, so output `k` is real frame `k`'s own completed region.
    let output = outputs
        .get(marker_frame as usize)
        .expect("enough frames were pushed for frame `radius`'s own output to have emitted");

    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in (MARKER_Y0 + INTERIOR_MARGIN)..(MARKER_Y0 + MARKER_SIZE - INTERIOR_MARGIN) {
        for x in (MARKER_X0 + INTERIOR_MARGIN)..(MARKER_X0 + MARKER_SIZE - INTERIOR_MARGIN) {
            sum += output[(y * width + x) as usize] as f64;
            count += 1;
        }
    }

    let mean = sum / count as f64;
    eprintln!("output_carries_its_own_frames_marker_no_other_frame_has: marker interior mean = {mean:.4}");

    assert!(
        mean > 0.75,
        "expected frame {marker_frame}'s marker (planted at {MARKER}) to survive denoising with a \
         clear margin over textured_base's own ceiling of 0.65, got mean {mean:.4} over the \
         marker's interior; this would fail if the collaborative pass ever centred on a \
         different physical ring slot than the caller meant"
    );
}

#[test]
fn flush_emits_exactly_the_pushed_frame_count() {
    let client = make_client();
    let (width, height) = (64u32, 64u32);
    let radius = 2u32;
    let base = textured_base(width, height);
    let frame_count = 7u32;

    let params = static_clip_params(radius);
    let mut denoiser = Nl4dDenoiser::new(&client, params, width, height).expect("construction failed");

    let mut emitted = 0usize;
    for seed in 0..frame_count {
        let frame = noisy_field_over(&base, width, height, SIGMA, seed);
        denoiser.push_frame(&frame);
        if denoiser.denoise().expect("denoise failed").is_some() {
            emitted += 1;
        }
    }

    denoiser.flush(|_| emitted += 1).expect("flush failed");

    assert_eq!(
        emitted, frame_count as usize,
        "expected exactly {frame_count} emitted frames"
    );
}

/// Every output of a fresh luma denoiser with the noise map over `frames`.
fn ramp_outputs(frames: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let client = make_client();
    let params = ramp_params(ChannelMode::Luma, 1.0);
    let mut denoiser =
        Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("construction failed");
    let mut outputs = Vec::new();

    for frame in frames {
        denoiser.push_frame(frame);
        if let Some(output) = denoiser.denoise().expect("denoise failed") {
            outputs.push(output);
        }
    }

    denoiser
        .flush(|frame| {
            let output = frame.to_vec();
            outputs.push(output);
        })
        .expect("flush failed");

    outputs
}

#[test]
fn nl4d_output_is_byte_identical_across_runs() {
    let frames = ramp_clip(1);
    let first = ramp_outputs(&frames);
    let second = ramp_outputs(&frames);

    let frame_count = first.len();
    let expected_count = frames.len();
    assert_eq!(frame_count, expected_count, "one output per input frame");

    let first_bits: Vec<u32> = first.iter().flatten().map(|value| value.to_bits()).collect();
    let second_bits: Vec<u32> = second.iter().flatten().map(|value| value.to_bits()).collect();
    assert_eq!(first_bits, second_bits);
}

/// Runs the denoiser's collaborative and aggregation kernels standalone on a single-frame ring at
/// `radius = 1`, with both neighbours below every `c_min`.
///
/// Grouping, filter, noise floor and `c_min` match the denoiser, so the only difference is that
/// no neighbour gives a member.
#[expect(
    clippy::too_many_arguments,
    reason = "the test helper takes the full set of parameters its cases vary"
)]
fn run_centre_frame_only(
    client: &GpuClient,
    noisy_centre: &[f32],
    width: u32,
    height: u32,
    spatial_radius: u32,
    c_min: f32,
    lambda_ht: f32,
    sigma: f32,
    variant: CollabVariant,
) -> Vec<f32> {
    let channels = 1u32;
    let refs = ref_count(width, height);
    let pixels = (width * height) as usize;
    let frame_len = pixels;

    let ring_buf = client.upload(noisy_centre).expect("upload ring");
    let mv_dummy = client.upload(&[0i32; 4]).expect("upload mv");
    let conf_dummy = client.upload(&[f32::NEG_INFINITY; 2]).expect("upload conf");
    let neighbour_slots_dummy = client.upload(&[0u32; 2]).expect("upload slots");
    let group_weight = client
        .alloc(refs as u64 * WORD_BYTES)
        .expect("alloc group_weight");

    let dct_profile = dct_noise_profile(0.0);
    let mut derived = DerivedValues::default();
    derived.sigma[0] = sigma;
    derived.weight_scale = weight_scale(sigma, &dct_profile);
    let noise_words = derived.to_words();
    let noise_buf = client.upload(&noise_words).expect("upload noise");

    let kaiser = kaiser_window(0.0);
    let dct_profile_buf = client.upload(&dct_profile).expect("upload profile");
    let kaiser_buf = client.upload(&kaiser).expect("upload kaiser");
    let noise_map = nan_cell_map(client, width, height).expect("noise map");

    let accum = client.alloc(frame_len as u64 * WORD_BYTES).expect("alloc accum");
    let wsum = client.alloc(pixels as u64 * WORD_BYTES).expect("alloc wsum");
    let output = client.alloc(frame_len as u64 * WORD_BYTES).expect("alloc output");

    let frame = CollabFrame {
        width,
        height,
        channels,
    };
    let accumulators = CollabAccumulators {
        accum: &accum,
        wsum: &wsum,
    };
    client
        .run_collab_zero_accum(&accumulators, 0, pixels as u32, channels)
        .expect("zero region");

    let grid_frame_count = grid_frames(1);
    let launch = CollabFusedLaunch {
        ring: &ring_buf,
        search_ring: None,
        mv_field: &mv_dummy,
        confidence: &conf_dummy,
        neighbour_slots: &neighbour_slots_dummy,
        noise: &noise_buf,
        colour_gains: None,
        colour_means: None,
        noise_map: Some(&noise_map),
        dct_profile: &dct_profile_buf,
        kaiser: &kaiser_buf,
        grain_autocov: None,
        accum: &accum,
        wsum: &wsum,
        group_weight: &group_weight,
        centre_slot: 0,
        c_min,
        lambda_ht,
        accum_scale: ACCUM_SCALE,
        colour_scale: 0.0,
        colour_on: false,
        pool_ratio: 0.0,
        radius: 1,
        grid_frames: grid_frame_count,
        mv_stride: 2,
        conf_stride: 1,
        blk_step: 8,
        blksize: 8,
        blocks_x: 1,
        blocks_y: 1,
        width,
        height,
        channels,
        spatial_radius,
        pooled: false,
    };
    client.run_collab_fused(&launch, variant).expect("collab_fused");

    client
        .run_collab_normalise(&accumulators, &kaiser_buf, &output, 0, frame)
        .expect("normalise");

    client.read(&output).expect("readback failed")
}

/// On a static clip, grouping across the temporal window cancels more grain than grouping within
/// the centre frame alone.
///
/// Both arms run the same kernel with the same `spatial_radius`, `c_min`, `lambda_ht` and fixed
/// `sigma` over the same noisy centre frame. Frame `radius` emits `radius` passes after its own,
/// so `3 * radius + 1` frames are pushed.
#[test]
fn temporal_grouping_beats_centre_frame_grouping_on_a_static_clip() {
    let client = make_client();
    let (width, height) = (64u32, 64u32);
    let radius = 2u32;
    let base = textured_base(width, height);

    let noisy_frames: Vec<Vec<f32>> = (0..(3 * radius + 1))
        .map(|seed| noisy_field_over(&base, width, height, SIGMA, seed))
        .collect();
    let centre_index = radius as usize;

    let params = static_clip_params(radius);
    let mut denoiser = Nl4dDenoiser::new(&client, params, width, height).expect("construction failed");
    let mut outputs: Vec<Vec<f32>> = Vec::new();
    for frame in &noisy_frames {
        denoiser.push_frame(frame);
        if let Some(frame) = denoiser.denoise().expect("denoise failed") {
            outputs.push(frame);
        }
    }

    let temporal_out = outputs
        .get(centre_index)
        .expect("enough frames were pushed for frame `radius`'s own output to have emitted")
        .clone();

    let variant = CollabVariant::BASELINE;
    let centre_out = run_centre_frame_only(
        &client,
        &noisy_frames[centre_index],
        width,
        height,
        SPATIAL_RADIUS,
        C_MIN,
        LAMBDA_HT,
        SIGMA,
        variant,
    );

    let temporal_psnr = psnr(&temporal_out, &base);
    let centre_psnr = psnr(&centre_out, &base);

    eprintln!(
        "temporal_grouping_beats_centre_frame_grouping_on_a_static_clip: radius=2 \
         PSNR={temporal_psnr:.4} dB, centre frame PSNR={centre_psnr:.4} dB, delta={:.4} dB",
        temporal_psnr - centre_psnr
    );

    assert!(
        temporal_psnr > centre_psnr + 0.5,
        "expected the radius-2 arm to beat the centre-frame arm by at least 0.5 dB, got \
         radius-2={temporal_psnr:.4} dB centre frame={centre_psnr:.4} dB"
    );
}

/// Isolates cross-frame aggregation's own contribution from temporal grouping's.
///
/// Both arms group across the same radius-2 window with the same `lambda_ht` and kernel. The
/// cross-frame arm is the denoiser itself, which keeps every member that matched into the judged
/// frame from any pass. The centre-only arm runs the one pass centred on that frame through the
/// same `FrameFront` front end and reads back only the centre slot's region of the ring. Each
/// member scatters into the region of the frame it was matched in, so that region holds exactly
/// the members whose own frame is the centre.
#[test]
fn cross_frame_aggregation_beats_centre_only_at_the_same_lambda() {
    let client = make_client();
    let (width, height) = (64u32, 64u32);
    let radius = 2u32;
    let base = textured_base(width, height);

    let frame_count = 3 * radius + 1;
    let frames: Vec<Vec<f32>> = (0..frame_count)
        .map(|seed| noisy_field_over(&base, width, height, SIGMA, seed))
        .collect();
    let judged_frame = radius as usize;

    let params = static_clip_params(radius);
    let mut denoiser = Nl4dDenoiser::new(&client, params, width, height).expect("construction failed");
    let mut outputs: Vec<Vec<f32>> = Vec::new();
    for frame in &frames {
        denoiser.push_frame(frame);
        if let Some(frame) = denoiser.denoise().expect("denoise failed") {
            outputs.push(frame);
        }
    }

    let cross_frame_out = outputs
        .get(judged_frame)
        .expect("enough frames were pushed for frame `radius`'s own output to have emitted")
        .clone();

    let clip_params = static_clip_params(radius);
    let front_params = FrontParams::new(clip_params.nlm.channels, radius, clip_params.nlm.hq);
    let mut front = FrameFront::new(&client, front_params, width, height).expect("front");

    let pixels = (width * height) as usize;
    let refs = ref_count(width, height);
    let total_frames = 1 + 2 * radius;

    let mut centre_only_out: Option<Vec<f32>> = None;
    let mut pass_index = 0u32;
    for frame in &frames {
        let plane = client.upload(frame).expect("upload frame");
        front
            .push_planes(&[plane], SampleFormat::F32)
            .expect("push_planes failed");

        let Some(view) = front.submit_machinery(radius).expect("submit_machinery failed") else {
            continue;
        };

        if pass_index != radius {
            pass_index += 1;
            continue;
        }

        let centre_slot = view.centre_slot;
        let neighbour_slots_buf = client.upload(&view.neighbour_slots).expect("upload slots");

        let sigmas = front.current_sigmas_temporal_only();
        let profile = dct_noise_profile(0.0);
        let mut derived = DerivedValues::default();
        derived.sigma[0] = sigmas[0];
        derived.weight_scale = weight_scale(sigmas[0], &profile);
        let noise_words = derived.to_words();
        let noise_buf = client.upload(&noise_words).expect("upload noise");

        let kaiser = kaiser_window(0.0);
        let profile_buf = client.upload(&profile).expect("upload profile");
        let kaiser_buf = client.upload(&kaiser).expect("upload kaiser");
        let noise_map = nan_cell_map(&client, width, height).expect("noise map");

        let accum_scale = cross_frame_accum_scale(SPATIAL_RADIUS, radius);

        let group_weight = client
            .alloc(refs as u64 * WORD_BYTES)
            .expect("alloc group_weight");
        let zeroed_accum = vec![0i32; pixels * total_frames as usize];
        let zeroed_wsum = vec![0i32; pixels * total_frames as usize];
        let accum = client.upload(&zeroed_accum).expect("upload accum");
        let wsum = client.upload(&zeroed_wsum).expect("upload wsum");
        let output = client.alloc(pixels as u64 * WORD_BYTES).expect("alloc output");

        let motion = front.grouping_ctx();
        let grid_frame_count = grid_frames(radius);

        let launch = CollabFusedLaunch {
            ring: &view.input,
            search_ring: None,
            mv_field: &view.mv_field,
            confidence: &view.confidence,
            neighbour_slots: &neighbour_slots_buf,
            noise: &noise_buf,
            colour_gains: None,
            colour_means: None,
            noise_map: Some(&noise_map),
            dct_profile: &profile_buf,
            kaiser: &kaiser_buf,
            grain_autocov: None,
            accum: &accum,
            wsum: &wsum,
            group_weight: &group_weight,
            centre_slot,
            c_min: C_MIN,
            lambda_ht: LAMBDA_HT,
            accum_scale,
            colour_scale: 0.0,
            colour_on: false,
            pool_ratio: 0.0,
            radius,
            grid_frames: grid_frame_count,
            mv_stride: view.mv_stride,
            conf_stride: view.conf_stride,
            blk_step: motion.step,
            blksize: motion.blksize,
            blocks_x: motion.blocks_x,
            blocks_y: motion.blocks_y,
            width,
            height,
            channels: 1,
            spatial_radius: SPATIAL_RADIUS,
            pooled: false,
        };
        client
            .run_collab_fused(&launch, CollabVariant::BASELINE)
            .expect("collab_fused");

        let frame_desc = CollabFrame {
            width,
            height,
            channels: 1,
        };
        let accumulators = CollabAccumulators {
            accum: &accum,
            wsum: &wsum,
        };
        client
            .run_collab_normalise(
                &accumulators,
                &kaiser_buf,
                &output,
                centre_slot * pixels as u32,
                frame_desc,
            )
            .expect("normalise");

        let centre_only: Vec<f32> = client.read(&output).expect("readback failed");
        assert!(
            centre_only.iter().all(|value| value.is_finite()),
            "the centre-only arm left a pixel with no contribution at all"
        );

        centre_only_out = Some(centre_only);
        break;
    }

    let centre_only_out = centre_only_out.expect("the pass centred on real frame `radius` must have run");

    let cross_frame_psnr = psnr(&cross_frame_out, &base);
    let centre_only_psnr = psnr(&centre_only_out, &base);

    eprintln!(
        "cross_frame_aggregation_beats_centre_only_at_the_same_lambda: cross-frame PSNR={cross_frame_psnr:.4} \
         dB, centre-only PSNR={centre_only_psnr:.4} dB, delta={:.4} dB",
        cross_frame_psnr - centre_only_psnr
    );

    assert!(
        cross_frame_psnr > centre_only_psnr,
        "expected cross-frame aggregation to remove more noise than centre-only at the same \
         lambda_ht, got cross-frame={cross_frame_psnr:.4} dB centre-only={centre_only_psnr:.4} dB"
    );
}

/// A clip where every frame is the previous one shifted right by 2 pixels must report
/// `[2 * k, 0]` toward the neighbour at offset `k` once the first pass has run.
///
/// Each frame carries its own noise, so the motion pass reads grained content.
#[test]
fn motion_snapshot_reports_the_field_the_pass_used() {
    let client = make_client();
    let (width, height) = (96u32, 96u32);
    let radius = 2u32;
    let base = textured_base(width, height);
    let frames: Vec<Vec<f32>> = (0..5i32)
        .map(|k| {
            let mut shifted = vec![0.0f32; (width * height) as usize];
            for y in 0..height {
                for x in 0..width {
                    let source_x = (x as i32 - 2 * (k - 2)).clamp(0, width as i32 - 1) as u32;
                    shifted[(y * width + x) as usize] = base[(y * width + source_x) as usize];
                }
            }

            noisy_field_over(&shifted, width, height, SIGMA, k as u32)
        })
        .collect();

    let params = static_clip_params(radius);
    let mut denoiser = Nl4dDenoiser::new(&client, params, width, height).expect("construction failed");
    assert!(
        denoiser.motion_snapshot().expect("snapshot").is_none(),
        "no pass has run yet"
    );

    for frame in &frames {
        denoiser.push_frame(frame);
        let _ = denoiser.denoise().expect("denoise failed");
    }

    let snapshot = denoiser
        .motion_snapshot()
        .expect("snapshot")
        .expect("a pass has run");
    assert_eq!(snapshot.offsets, vec![-2, -1, 1, 2]);
    assert_eq!(snapshot.step, 4);
    assert_eq!(snapshot.blksize, 8);

    // Block (8, 8) covers pixels 30..38, well inside the frame.
    let block = (8 * snapshot.blocks_x + 8) as usize;
    for (neighbour, &k) in snapshot.offsets.iter().enumerate() {
        assert_eq!(
            snapshot.vectors[neighbour][block],
            [2 * k, 0],
            "neighbour k={k} should be tracked as a 2*k pixel shift"
        );
        assert!(
            snapshot.confidence[neighbour][block] > 0.5,
            "a clean shift must score confidently"
        );
    }
}

/// The shipped default parameters, with `channels` switched to `Luma` because these fixtures only
/// synthesise a single plane.
fn shipped_default_params() -> Nl4dParams {
    let defaults = Nl4dParams::default();
    let nlm = NlmParams {
        channels: ChannelMode::Luma,
        ..defaults.nlm
    };

    Nl4dParams { nlm, ..defaults }
}

/// Runs the shipped defaults over a clean static clip, then a noisy one.
///
/// A static clip's true motion is zero everywhere, so the tracked field must read exactly zero
/// at an interior block. A dispatch that read the wrong pyramid slot, neighbour or stride would
/// pull in a mismatched vector. The clean clip has no noise, because the estimator's noise-driven
/// wobble would mask that small displacement. The noisy clip must then gain at least 6 dB, since a
/// corrupt field would feed grouping the wrong candidates.
#[test]
fn shipped_defaults_denoise_a_static_clip_and_track_its_field_as_zero() {
    let client = make_client();
    let (width, height) = (96u32, 96u32);
    let base = textured_base(width, height);
    let shipped_params = shipped_default_params();
    let radius = shipped_params.temporal_radius;
    let frame_count = (3 * radius + 1 + lookahead_frames(radius)) as usize;

    let clean_params = shipped_default_params();
    let mut clean_denoiser = Nl4dDenoiser::new(&client, clean_params, width, height)
        .expect("construction failed for the clean phase");
    for _ in 0..frame_count {
        clean_denoiser.push_frame(&base);
        let _ = clean_denoiser.denoise().expect("denoise failed");
    }

    let snapshot = clean_denoiser
        .motion_snapshot()
        .expect("snapshot")
        .expect("a pass ran");

    // Block (2, 2) spans pixels 16..32 on both axes, away from any edge clamping.
    let interior_block = (2 * snapshot.blocks_x + 2) as usize;
    for (neighbour, &k) in snapshot.offsets.iter().enumerate() {
        assert_eq!(
            snapshot.vectors[neighbour][interior_block],
            [0, 0],
            "neighbour k={k}: a static, noiseless clip's tracked field must read exactly \
             zero at an interior block; a nonzero vector here is what a wrong pyramid slot, \
             neighbour index, or stride in the motion pass looks like"
        );
    }

    let frames: Vec<Vec<f32>> = (0..frame_count as u32)
        .map(|seed| noisy_field_over(&base, width, height, SIGMA, seed))
        .collect();
    let noisy_params = shipped_default_params();
    let mut noisy_denoiser = Nl4dDenoiser::new(&client, noisy_params, width, height)
        .expect("construction failed for the noisy phase");
    let mut outputs: Vec<Vec<f32>> = Vec::new();
    for frame in &frames {
        noisy_denoiser.push_frame(frame);
        if let Some(frame) = noisy_denoiser.denoise().expect("denoise failed") {
            outputs.push(frame);
        }
    }

    noisy_denoiser
        .flush(|frame| {
            let values = frame.to_vec();
            outputs.push(values);
        })
        .expect("flush failed");

    assert_eq!(
        outputs.len(),
        frame_count,
        "expected one emitted frame per pushed frame"
    );

    for (i, output) in outputs.iter().enumerate() {
        let noisy_psnr = psnr(&frames[i], &base);
        let out_psnr = psnr(output, &base);
        assert!(
            out_psnr > noisy_psnr + 6.0,
            "frame {i}: expected at least a 6 dB PSNR improvement over the noisy input at the \
             shipped defaults, got noisy={noisy_psnr:.4} dB denoised={out_psnr:.4} dB"
        );
    }
}
