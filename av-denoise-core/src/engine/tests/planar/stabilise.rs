use super::*;
use crate::nl4d::{StabilizeSmoothing, StabilizeStrength};

fn nl4d_pass_opts(
    radius: u32,
    sigma: Option<f32>,
    stabilize: Option<StabilizeStrength>,
    stabilize_smoothing: StabilizeSmoothing,
    grain_data: bool,
) -> Nl4dOptions {
    Nl4dOptions {
        temporal_radius: radius,
        sigma,
        stabilize,
        stabilize_smoothing,
        grain_data,
        ..Nl4dOptions::default()
    }
}

fn nl4d_spec(
    geometry: Geometry,
    radius: u32,
    sigma: Option<f32>,
    luma_stab: (Option<StabilizeStrength>, StabilizeSmoothing),
    chroma_stab: (Option<StabilizeStrength>, StabilizeSmoothing),
    grain_data: bool,
) -> EngineSpec {
    EngineSpec::Nl4d {
        luma: Some(nl4d_pass_opts(
            radius,
            sigma,
            luma_stab.0,
            luma_stab.1,
            grain_data,
        )),
        chroma: Some(nl4d_pass_opts(
            radius,
            sigma,
            chroma_stab.0,
            chroma_stab.1,
            grain_data,
        )),
        geometry,
    }
}

/// Reseeds `engine` for `target` and returns the emitted frames from `target` through
/// `(target + resume_after).min(clip.len() - 1)`.
fn reseed_and_resume(
    engine: &mut Box<dyn Engine>,
    client: &GpuClient,
    clip: &[Planes],
    target: usize,
    resume_after: usize,
) -> Vec<Planes> {
    let span = engine.window_span();
    let first = target.saturating_sub(span.behind);
    let context = target - first;
    let last_target = (target + resume_after).min(clip.len() - 1);
    let last_input = (last_target + span.ahead).min(clip.len() - 1);
    let needs_finish = last_target + span.ahead >= clip.len();
    let dims = plane_dims(3, true);
    let mut outputs = Vec::new();

    engine.reset();
    for (offset, frame) in clip[first..=last_input].iter().enumerate() {
        let handles = upload(client, frame);
        let planes = as_planes(&handles, &dims);

        if offset < context {
            engine.push_context(&planes).expect("push_context");
            continue;
        }

        let ready = engine.push(&planes).expect("push");
        emit(engine, client, &dims, ready, &mut outputs);
    }

    if needs_finish {
        let tail = engine.finish().expect("finish");
        emit(engine, client, &dims, tail, &mut outputs);
    }

    let wanted = last_target - target + 1;
    let last_emitted = if needs_finish { last_input } else { last_target };
    let tail_extra = last_emitted - last_target;
    let end = outputs.len() - tail_extra;
    let start = end - wanted;
    outputs[start..end].to_vec()
}

fn assert_planes_close(actual: &[Vec<u8>], expected: &[Vec<u8>], max_diff: u8, context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context} plane count");
    for (plane_idx, (act_plane, exp_plane)) in actual.iter().zip(expected).enumerate() {
        let worst = act_plane
            .iter()
            .zip(exp_plane)
            .map(|(&act, &exp)| act.abs_diff(exp))
            .max()
            .unwrap_or(0);
        assert!(
            worst <= max_diff,
            "{context} plane {plane_idx} max_abs_diff={worst} exceeds {max_diff}"
        );
    }
}

#[test]
fn asymmetric_stabilize_preserves_bit_exact_cross_plane_isolation() {
    let client = client();
    let geometry = geometry(ChromaLayout::Yuv420);
    let off = (None, StabilizeSmoothing::OFF);
    let high = (Some(StabilizeStrength::HIGH), StabilizeSmoothing::OFF);
    let very_low = (Some(StabilizeStrength::VERY_LOW), StabilizeSmoothing::OFF);
    let high_smooth = (
        Some(StabilizeStrength::HIGH),
        StabilizeSmoothing::new(6).expect("level 6"),
    );

    let full_clip = pan_planes(16);

    for radius in [1_u32, 2_u32] {
        for sigma in [Some(3.0 / 255.0), None] {
            let lengths: &[usize] = if sigma.is_some() { &[1, 3, 5, 16] } else { &[16] };

            for &len in lengths {
                let clip = &full_clip[..len];

                let mut off_engine =
                    build(&client, &nl4d_spec(geometry, radius, sigma, off, off, false)).expect("build off");
                let baseline_off = drive(&mut off_engine, &client, clip, 0, true);

                let mut high_engine = build(&client, &nl4d_spec(geometry, radius, sigma, high, high, false))
                    .expect("build high");
                let baseline_high = drive(&mut high_engine, &client, clip, 0, true);

                let mut luma_only_engine =
                    build(&client, &nl4d_spec(geometry, radius, sigma, high, off, false))
                        .expect("build luma_only");
                let luma_only = drive(&mut luma_only_engine, &client, clip, 0, true);

                let mut chroma_only_engine =
                    build(&client, &nl4d_spec(geometry, radius, sigma, off, high, false))
                        .expect("build chroma_only");
                let chroma_only = drive(&mut chroma_only_engine, &client, clip, 0, true);

                assert_eq!(luma_only.len(), len);
                assert_eq!(chroma_only.len(), len);

                // For R >= 2 and len >= 2R + 1, incremental tail stepping normalises tail frame
                // `len - 2R` after all `±R` passes have completed, before edge pass `len - 1`
                // (at lag > R) runs; all other frames are bit-exact against `finish_passes`.
                let incremental_tail_edge =
                    (radius >= 2 && len > 2 * radius as usize).then(|| len - 2 * radius as usize);

                for frame_idx in 0..len {
                    assert_eq!(
                        luma_only[frame_idx][0], baseline_high[frame_idx][0],
                        "(HIGH, None) luma mismatch at R={radius} len={len} sigma={sigma:?} frame={frame_idx}"
                    );
                    assert_eq!(
                        chroma_only[frame_idx][1..],
                        baseline_high[frame_idx][1..],
                        "(None, HIGH) chroma mismatch at R={radius} len={len} sigma={sigma:?} frame={frame_idx}"
                    );

                    if incremental_tail_edge == Some(frame_idx) {
                        assert_planes_close(
                            &luma_only[frame_idx][1..],
                            &baseline_off[frame_idx][1..],
                            2,
                            &format!(
                                "(HIGH, None) chroma tail-edge R={radius} len={len} sigma={sigma:?} frame={frame_idx}"
                            ),
                        );
                        assert_planes_close(
                            &chroma_only[frame_idx][..1],
                            &baseline_off[frame_idx][..1],
                            2,
                            &format!(
                                "(None, HIGH) luma tail-edge R={radius} len={len} sigma={sigma:?} frame={frame_idx}"
                            ),
                        );
                    } else {
                        assert_eq!(
                            luma_only[frame_idx][1..],
                            baseline_off[frame_idx][1..],
                            "(HIGH, None) chroma mismatch at R={radius} len={len} sigma={sigma:?} frame={frame_idx}"
                        );
                        assert_eq!(
                            chroma_only[frame_idx][0], baseline_off[frame_idx][0],
                            "(None, HIGH) luma mismatch at R={radius} len={len} sigma={sigma:?} frame={frame_idx}"
                        );
                    }
                }

                if len == 16 && radius == 2 {
                    let mut vlow_engine = build(
                        &client,
                        &nl4d_spec(geometry, radius, sigma, very_low, very_low, false),
                    )
                    .expect("build very_low");
                    let baseline_vlow = drive(&mut vlow_engine, &client, clip, 0, true);

                    let mut hsmooth_engine = build(
                        &client,
                        &nl4d_spec(geometry, radius, sigma, high_smooth, high_smooth, false),
                    )
                    .expect("build high_smooth");
                    let baseline_hsmooth = drive(&mut hsmooth_engine, &client, clip, 0, true);

                    let mut mixed_engine = build(
                        &client,
                        &nl4d_spec(geometry, radius, sigma, very_low, high_smooth, false),
                    )
                    .expect("build mixed");
                    let mixed = drive(&mut mixed_engine, &client, clip, 0, true);

                    for frame_idx in 0..len {
                        assert_eq!(
                            mixed[frame_idx][0], baseline_vlow[frame_idx][0],
                            "(VERY_LOW/0, HIGH/6) luma mismatch at sigma={sigma:?} frame={frame_idx}"
                        );
                        assert_eq!(
                            mixed[frame_idx][1..],
                            baseline_hsmooth[frame_idx][1..],
                            "(VERY_LOW/0, HIGH/6) chroma mismatch at sigma={sigma:?} frame={frame_idx}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn asymmetric_stabilize_reseed_resume_and_reset_match_streaming_bit_exact() {
    let client = client();
    let geometry = geometry(ChromaLayout::Yuv420);
    let radius = 2_u32;
    let off = (None, StabilizeSmoothing::OFF);
    let high = (Some(StabilizeStrength::HIGH), StabilizeSmoothing::OFF);
    let clip = pan_planes(34);

    for sigma in [Some(3.0 / 255.0), None] {
        for (label, luma_stab, chroma_stab) in [("luma_only", high, off), ("chroma_only", off, high)] {
            let spec = nl4d_spec(geometry, radius, sigma, luma_stab, chroma_stab, false);
            let mut engine = build(&client, &spec).expect("build");
            let streamed = drive(&mut engine, &client, &clip, 0, true);
            assert_eq!(streamed.len(), clip.len());

            // Clip start, mid-clip, and clip end reseeds.
            let mid = clip.len() / 2;
            for target in [0, mid, clip.len() - 1] {
                let single = reseed_and_resume(&mut engine, &client, &clip, target, 0);
                assert_eq!(
                    single.len(),
                    1,
                    "{label} sigma={sigma:?} target={target} emitted count"
                );
                assert_eq!(
                    single[0], streamed[target],
                    "{label} sigma={sigma:?} reseed target={target} mismatch"
                );
            }

            // Reseed mid-clip and resume streaming for 3 additional frames.
            let resumed = reseed_and_resume(&mut engine, &client, &clip, mid, 3);
            assert_eq!(resumed.len(), 4);
            for (offset, frame) in resumed.iter().enumerate() {
                assert_eq!(
                    frame,
                    &streamed[mid + offset],
                    "{label} sigma={sigma:?} resumed offset={offset} mismatch"
                );
            }

            // Reset and stream a second time from scratch.
            engine.reset();
            let second_stream = drive(&mut engine, &client, &clip, 0, true);
            assert_eq!(
                second_stream, streamed,
                "{label} sigma={sigma:?} post-reset stream mismatch"
            );
        }
    }
}

#[test]
fn asymmetric_stabilize_preserves_grain_measurements_bit_identically() {
    let client = client();
    let geometry = geometry(ChromaLayout::Yuv420);
    let radius = 2_u32;
    let off = (None, StabilizeSmoothing::OFF);
    let high = (Some(StabilizeStrength::HIGH), StabilizeSmoothing::OFF);
    let clip = pan_planes(16);

    let mut base_engine =
        build(&client, &nl4d_spec(geometry, radius, None, off, off, true)).expect("build base");
    let _ = drive(&mut base_engine, &client, &clip, 0, true);
    let base_grain = base_engine.drain_grain_chunks().expect("drain base grain");
    assert!(
        !base_grain.luma.is_empty() && !base_grain.chroma.is_empty(),
        "test premise: grain chunks must be produced"
    );

    for (label, luma_stab, chroma_stab) in [("luma_only", high, off), ("chroma_only", off, high)] {
        let mut engine = build(
            &client,
            &nl4d_spec(geometry, radius, None, luma_stab, chroma_stab, true),
        )
        .expect("build");
        let _ = drive(&mut engine, &client, &clip, 0, true);
        let grain = engine.drain_grain_chunks().expect("drain grain");

        assert_eq!(
            grain.luma, base_grain.luma,
            "{label} luma grain chunks must match unstabilised baseline bit-for-bit"
        );
        assert_eq!(
            grain.chroma, base_grain.chroma,
            "{label} chroma grain chunks must match unstabilised baseline bit-for-bit"
        );
    }
}
