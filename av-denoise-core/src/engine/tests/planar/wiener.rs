use super::*;
use crate::nl4d::{StabilizeStrength, WienerStrength};

fn nl4d_pass_opts(
    radius: u32,
    sigma: Option<f32>,
    wiener: Option<WienerStrength>,
    stabilize: Option<StabilizeStrength>,
    grain_data: bool,
) -> Nl4dOptions {
    Nl4dOptions {
        temporal_radius: radius,
        sigma,
        wiener,
        stabilize,
        grain_data,
        ..Nl4dOptions::default()
    }
}

fn assert_planes_exact(
    actual: &[Planes],
    expected: &[Planes],
    plane_indices: &[usize],
    tail_edge: Option<usize>,
    label: &str,
) {
    assert_eq!(actual.len(), expected.len(), "{label}: frame count");
    for (frame_idx, (act, exp)) in actual.iter().zip(expected).enumerate() {
        for &plane_idx in plane_indices {
            if tail_edge == Some(frame_idx) {
                let worst = act[plane_idx]
                    .iter()
                    .zip(&exp[plane_idx])
                    .map(|(&lhs, &rhs)| lhs.abs_diff(rhs))
                    .max()
                    .unwrap_or(0);
                assert!(
                    worst <= 2,
                    "{label}: tail-edge frame {frame_idx} plane {plane_idx} max_abs_diff={worst} > 2"
                );
            } else {
                assert_eq!(
                    act[plane_idx], exp[plane_idx],
                    "{label}: frame {frame_idx} plane {plane_idx} must be bit-identical"
                );
            }
        }
    }
}

#[test]
fn asymmetric_dual_plane_wiener_and_stabilise_lockstep_isolation_and_grain() {
    let gpu = client();
    let geom = geometry(ChromaLayout::Yuv420);
    let radius = 2_u32;
    let sigma = Some(3.0 / 255.0);
    let clip = pan_planes(16);
    let tail_edge = Some(clip.len() - 2 * radius as usize);

    let run_spec = |luma_opt: Option<Nl4dOptions>, chroma_opt: Option<Nl4dOptions>| {
        let spec = EngineSpec::Nl4d {
            luma: luma_opt,
            chroma: chroma_opt,
            geometry: geom,
        };
        let mut engine = build(&gpu, &spec).expect("build planar engine");
        let outputs = drive(&mut engine, &gpu, &clip, 0, true);
        let grain = engine.drain_grain_chunks().expect("drain grain");
        (outputs, grain, engine.window_span())
    };

    let off = nl4d_pass_opts(radius, sigma, None, None, true);
    let w_only = nl4d_pass_opts(radius, sigma, Some(WienerStrength::HIGH), None, true);
    let s_only = nl4d_pass_opts(radius, sigma, None, Some(StabilizeStrength::MEDIUM), true);
    let both = nl4d_pass_opts(
        radius,
        sigma,
        Some(WienerStrength::HIGH),
        Some(StabilizeStrength::MEDIUM),
        true,
    );

    let (base_off, base_grain, span_0) = run_spec(Some(off), Some(off));
    let (base_w, grain_w, span_1) = run_spec(Some(w_only), Some(w_only));
    let (base_s, grain_s, span_s) = run_spec(Some(s_only), Some(s_only));
    let (base_both, grain_both, span_2) = run_spec(Some(both), Some(both));

    assert_eq!(span_1.behind, span_0.behind + radius as usize);
    assert_eq!(span_s.behind, span_1.behind);
    assert_eq!(span_2.behind, span_0.behind + 2 * radius as usize);
    assert_eq!(grain_w, base_grain, "wiener-only grain invariance");
    assert_eq!(grain_s, base_grain, "stabilise-only grain invariance");
    assert_eq!(grain_both, base_grain, "wiener+stabilise grain invariance");

    // Luma Wiener+Stabilise, Chroma off.
    let (asym_l2_c0, grain_l2_c0, span_l2_c0) = run_spec(Some(both), Some(off));
    assert_eq!(span_l2_c0, span_2);
    assert_planes_exact(&asym_l2_c0, &base_both, &[0], None, "L2/C0 luma");
    assert_planes_exact(&asym_l2_c0, &base_off, &[1, 2], tail_edge, "L2/C0 chroma");
    assert_eq!(grain_l2_c0, base_grain, "L2/C0 grain invariance");

    // Luma Wiener+Stabilise, Chroma Stabilise-only.
    let (asym_l2_cs, grain_l2_cs, span_l2_cs) = run_spec(Some(both), Some(s_only));
    assert_eq!(span_l2_cs, span_2);
    assert_planes_exact(&asym_l2_cs, &base_both, &[0], None, "L2/CS luma");
    assert_planes_exact(&asym_l2_cs, &base_s, &[1, 2], None, "L2/CS chroma");
    assert_eq!(grain_l2_cs, base_grain, "L2/CS grain invariance");

    // Luma Wiener+Stabilise, Chroma Wiener-only.
    let (asym_l2_cw, grain_l2_cw, span_l2_cw) = run_spec(Some(both), Some(w_only));
    assert_eq!(span_l2_cw, span_2);
    assert_planes_exact(&asym_l2_cw, &base_both, &[0], None, "L2/CW luma");
    assert_planes_exact(&asym_l2_cw, &base_w, &[1, 2], None, "L2/CW chroma");
    assert_eq!(grain_l2_cw, base_grain, "L2/CW grain invariance");

    // Luma off (passthrough + guides_only +2R), Chroma Wiener+Stabilise
    // (exercises LumaMotionRing subpixel=true, GuidesDelay(+2R), and PassthroughRing).
    let (chroma_only_both, _, span_c2) = run_spec(None, Some(both));
    assert_eq!(span_c2, span_2);
    assert_planes_exact(
        &chroma_only_both,
        &clip,
        &[0],
        None,
        "Chroma-only Luma passthrough",
    );
    assert_planes_exact(&chroma_only_both, &base_both, &[1, 2], None, "Chroma-only chroma");

    // Luma-only Wiener+Stabilise preserves chroma passthrough bit-exactly and denoises luma.
    let (luma_only_both, _, span_l2) = run_spec(Some(both), None);
    assert_eq!(span_l2, span_2);
    assert_eq!(luma_only_both.len(), clip.len());
    assert_ne!(
        luma_only_both[0][0], clip[0][0],
        "Luma-only Wiener+Stabilise must denoise luma"
    );
    assert_planes_exact(
        &luma_only_both,
        &clip,
        &[1, 2],
        None,
        "Luma-only chroma passthrough",
    );
}

#[test]
fn chroma_wiener_only_without_grain_or_stabilise_allocates_subpixel_ring_and_reseeds() {
    let gpu = client();
    let geom = geometry(ChromaLayout::Yuv420);
    let radius = 2_u32;
    let sigma = Some(3.0 / 255.0);
    let clip = pan_planes(26);
    let tail_edge = Some(clip.len() - 2 * radius as usize);

    // Strictly grain_data = false, stabilize = None so LumaMotionRing subpixel=true is driven
    // exclusively by chroma `options.wiener.is_some()`.
    let off_no_grain = nl4d_pass_opts(radius, sigma, None, None, false);
    let wiener_no_grain = nl4d_pass_opts(radius, sigma, Some(WienerStrength::HIGH), None, false);
    let both_no_grain = nl4d_pass_opts(
        radius,
        sigma,
        Some(WienerStrength::HIGH),
        Some(StabilizeStrength::MEDIUM),
        false,
    );

    let base_off_spec = EngineSpec::Nl4d {
        luma: Some(off_no_grain),
        chroma: Some(off_no_grain),
        geometry: geom,
    };
    let mut base_off_eng = build(&gpu, &base_off_spec).expect("build base off");
    let base_off = drive(&mut base_off_eng, &gpu, &clip, 0, true);

    let base_w_spec = EngineSpec::Nl4d {
        luma: Some(wiener_no_grain),
        chroma: Some(wiener_no_grain),
        geometry: geom,
    };
    let mut base_w_eng = build(&gpu, &base_w_spec).expect("build base wiener");
    let base_w = drive(&mut base_w_eng, &gpu, &clip, 0, true);

    // Luma: off (real Delay(R)), Chroma: Wiener-only (no grain, no stabilise).
    let l0_cw_spec = EngineSpec::Nl4d {
        luma: Some(off_no_grain),
        chroma: Some(wiener_no_grain),
        geometry: geom,
    };
    let mut l0_cw_eng = build(&gpu, &l0_cw_spec).expect("build L0/CW");
    let l0_cw = drive(&mut l0_cw_eng, &gpu, &clip, 0, true);
    assert_planes_exact(&l0_cw, &base_off, &[0], tail_edge, "L0/CW luma Delay(R)");
    assert_planes_exact(&l0_cw, &base_w, &[1, 2], None, "L0/CW chroma Wiener-only");

    // Chroma-only (Luma guides_only GuidesDelay(R) + PassthroughRing), Chroma: Wiener-only.
    let c_only_w_spec = EngineSpec::Nl4d {
        luma: None,
        chroma: Some(wiener_no_grain),
        geometry: geom,
    };
    let mut c_only_w_eng = build(&gpu, &c_only_w_spec).expect("build Chroma-only Wiener");
    let c_only_w = drive(&mut c_only_w_eng, &gpu, &clip, 0, true);
    assert_planes_exact(
        &c_only_w,
        &clip,
        &[0],
        None,
        "Chroma-only Wiener luma passthrough",
    );
    assert_planes_exact(&c_only_w, &base_w, &[1, 2], None, "Chroma-only Wiener chroma");

    // Dual-plane asymmetric reseed parity: (Luma: Wiener+Stabilise, Chroma: Wiener-only)
    // and (Luma: off, Chroma: Wiener-only).
    for (label, spec) in [
        ("L0/CW reseed", l0_cw_spec),
        (
            "L2/CW reseed",
            EngineSpec::Nl4d {
                luma: Some(both_no_grain),
                chroma: Some(wiener_no_grain),
                geometry: geom,
            },
        ),
    ] {
        let mut engine = build(&gpu, &spec).expect("build reseed engine");
        let streamed = drive(&mut engine, &gpu, &clip, 0, true);
        let span = engine.window_span();
        let target = span.behind + 4;
        let resume = 2_usize;
        let first = target - span.behind;
        let last_input = target + resume + span.ahead;
        let dims = plane_dims(3, true);

        engine.reset();
        let mut reseed_out = Vec::new();
        for (offset, frame) in clip[first..=last_input].iter().enumerate() {
            let handles = upload(&gpu, frame);
            let planes = as_planes(&handles, &dims);
            if offset < span.behind {
                engine.push_context(&planes).expect("push_context");
                continue;
            }

            let ready = engine.push(&planes).expect("push");
            emit(&mut engine, &gpu, &dims, ready, &mut reseed_out);
        }

        let start = reseed_out.len() - (resume + 1);
        for offset in 0..=resume {
            assert_eq!(
                reseed_out[start + offset],
                streamed[target + offset],
                "{label} frame {} must match streaming bit-identically",
                target + offset
            );
        }
    }
}

#[test]
fn short_and_tail_scenes_with_wiener_and_stabilise_preserve_luma_motion_ring() {
    let gpu = client();
    let geom = geometry(ChromaLayout::Yuv420);
    let max_clip = pan_planes(20);

    let cases: &[(u32, &[usize])] = &[
        (2, &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]),
        (1, &[4, 5, 7]),
    ];

    for &(radius, lengths) in cases {
        let opts = nl4d_pass_opts(
            radius,
            None,
            Some(WienerStrength::MEDIUM),
            Some(StabilizeStrength::MEDIUM),
            false,
        );
        let spec = EngineSpec::Nl4d {
            luma: Some(opts),
            chroma: Some(opts),
            geometry: geom,
        };
        let mut engine = build(&gpu, &spec).expect("build planar engine");

        for &len in lengths {
            let clip = &max_clip[..len];
            let outputs = drive(&mut engine, &gpu, clip, 0, true);
            assert_eq!(
                outputs.len(),
                len,
                "radius {radius} clip length {len} must emit every frame"
            );
        }
    }
}
