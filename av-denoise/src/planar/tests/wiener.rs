use super::pan_reseed::stream;
use super::reseed::{render_sequence, test_plane_options};
use crate::{
    Algorithm,
    ChannelIntent,
    ChromaSiting,
    Depth,
    FrameLayout,
    Nl4dOptions,
    PlanarDenoiser,
    PlaneOptions,
    Planes,
    StabilizeStrength,
    Subsampling,
    WienerStrength,
};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;

fn layout() -> FrameLayout {
    FrameLayout {
        width: WIDTH,
        height: HEIGHT,
        subsampling: Subsampling::Yuv420,
        depth: Depth::Eight,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

fn wiener_plane_options(
    sigma: Option<f32>,
    wiener: Option<WienerStrength>,
    stabilize: Option<StabilizeStrength>,
    luma_wiener: Option<Option<WienerStrength>>,
    chroma_wiener: Option<Option<WienerStrength>>,
    grain_data: bool,
) -> PlaneOptions {
    PlaneOptions {
        intent: ChannelIntent::LumaChroma,
        algorithm: Algorithm::Nl4d(Nl4dOptions {
            sigma,
            wiener,
            stabilize,
            grain_data,
            ..Nl4dOptions::default()
        }),
        luma_wiener,
        chroma_wiener,
        deterministic: true,
        ..test_plane_options(2)
    }
}

fn lcg(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    ((*state >> 40) as f32) / ((1_u64 << 24) as f32)
}

fn synth_clip(count: usize, seed: u64) -> Vec<Planes> {
    let mut rng = seed;
    let cw = (WIDTH / 2) as usize;
    let ch = (HEIGHT / 2) as usize;
    let mut frames = Vec::with_capacity(count);

    for frame_idx in 0..count {
        let mut y_plane = vec![0_u8; (WIDTH * HEIGHT) as usize];
        for py in 0..HEIGHT as usize {
            for px in 0..WIDTH as usize {
                let shift = (px as i32 - frame_idx as i32).rem_euclid(WIDTH as i32) as f32;
                let base = 110.0 + 30.0 * (shift * 0.12).sin() * (py as f32 * 0.10).cos();
                let noise = (lcg(&mut rng) - 0.5) * 14.0;
                y_plane[py * WIDTH as usize + px] = (base + noise).round().clamp(16.0, 235.0) as u8;
            }
        }

        let mut u_plane = vec![0_u8; cw * ch];
        let mut v_plane = vec![0_u8; cw * ch];
        for idx in 0..(cw * ch) {
            let n_u = (lcg(&mut rng) - 0.5) * 8.0;
            let n_v = (lcg(&mut rng) - 0.5) * 8.0;
            u_plane[idx] = (128.0 + n_u).round().clamp(16.0, 240.0) as u8;
            v_plane[idx] = (128.0 + n_v).round().clamp(16.0, 240.0) as u8;
        }

        frames.push(Planes {
            y: y_plane,
            u: u_plane,
            v: v_plane,
        });
    }

    frames
}

fn stream_with_grain(
    frame_layout: FrameLayout,
    options: &PlaneOptions,
    clip: &[Planes],
) -> (Vec<Planes>, crate::GrainChunks, crate::WindowSpan) {
    let mut denoiser = PlanarDenoiser::create(options, frame_layout).expect("create PlanarDenoiser");
    let span = denoiser.window_span();
    let outputs = stream(&mut denoiser, clip);
    let grain = denoiser.drain_grain_chunks().expect("drain grain");

    (outputs, grain, span)
}

#[test]
fn all_four_modes_window_span_frame_counts_and_avds_grain_invariance() {
    let frame_layout = layout();
    let clip = synth_clip(18, 42);
    let sigma = Some(4.0 / 255.0);

    let base_opts = wiener_plane_options(sigma, None, None, None, None, true);
    let (base_out, base_grain, span_0) = stream_with_grain(frame_layout, &base_opts, &clip);
    assert_eq!(base_out.len(), clip.len());
    assert!(
        !base_grain.luma.is_empty(),
        "baseline luma grain must be non-empty"
    );

    let stab_opts = wiener_plane_options(sigma, None, Some(StabilizeStrength::MEDIUM), None, None, true);
    let (stab_out, stab_grain, span_stab) = stream_with_grain(frame_layout, &stab_opts, &clip);
    assert_eq!(stab_out.len(), clip.len());
    assert_eq!(span_stab.behind, span_0.behind + 2);
    assert_eq!(span_stab.ahead, span_0.ahead + 2);

    let cases = [
        (
            "wiener_only",
            wiener_plane_options(sigma, Some(WienerStrength::HIGH), None, None, None, true),
            1_usize,
        ),
        (
            "wiener_and_stabilise",
            wiener_plane_options(
                sigma,
                Some(WienerStrength::HIGH),
                Some(StabilizeStrength::MEDIUM),
                None,
                None,
                true,
            ),
            2,
        ),
        (
            "asymmetric_luma_wiener_only",
            wiener_plane_options(
                sigma,
                None,
                None,
                Some(Some(WienerStrength::HIGH)),
                Some(None),
                true,
            ),
            1,
        ),
        (
            "asymmetric_chroma_both",
            wiener_plane_options(
                sigma,
                None,
                Some(StabilizeStrength::LOW),
                Some(None),
                Some(Some(WienerStrength::MEDIUM)),
                true,
            ),
            2,
        ),
    ];

    for (label, opts, extra_stages) in cases {
        let (outputs, grain, span) = stream_with_grain(frame_layout, &opts, &clip);
        assert_eq!(outputs.len(), clip.len(), "{label}: frame count");
        assert_eq!(
            span.behind,
            span_0.behind + 2 * extra_stages,
            "{label}: window_span.behind"
        );
        assert_eq!(
            span.ahead,
            span_0.ahead + 2 * extra_stages,
            "{label}: window_span.ahead"
        );
        assert_eq!(
            grain, stab_grain,
            "{label}: .avds grain chunks must be bit-identical across all post-staged modes"
        );
    }

    // At R=1, all 4 modes including (off, off) share an identical tail schedule and produce
    // 100% bit-identical .avds grain chunks.
    let r1_base = PlaneOptions {
        mode: crate::DenoisingMode::Temporal { radius: 1 },
        ..wiener_plane_options(sigma, None, None, None, None, true)
    };
    let (_, r1_base_grain, _) = stream_with_grain(frame_layout, &r1_base, &clip);
    for (label, wiener, stabilize) in [
        ("r1_wiener", Some(WienerStrength::HIGH), None),
        ("r1_stabilise", None, Some(StabilizeStrength::MEDIUM)),
        (
            "r1_both",
            Some(WienerStrength::HIGH),
            Some(StabilizeStrength::MEDIUM),
        ),
    ] {
        let r1_opts = PlaneOptions {
            mode: crate::DenoisingMode::Temporal { radius: 1 },
            ..wiener_plane_options(sigma, wiener, stabilize, None, None, true)
        };
        let (_, r1_grain, _) = stream_with_grain(frame_layout, &r1_opts, &clip);
        assert_eq!(
            r1_grain, r1_base_grain,
            "{label}: R=1 .avds grain chunks must be bit-identical to (off, off)"
        );
    }
}

#[test]
fn planar_reseed_parity_for_wiener_three_stage_and_asymmetric_modes() {
    let frame_layout = layout();
    let clip = synth_clip(28, 777);

    let configs = [
        (
            "wiener_pinned",
            wiener_plane_options(
                Some(4.0 / 255.0),
                Some(WienerStrength::HIGH),
                None,
                None,
                None,
                false,
            ),
        ),
        (
            "three_stage_pinned",
            wiener_plane_options(
                Some(4.0 / 255.0),
                Some(WienerStrength::HIGH),
                Some(StabilizeStrength::MEDIUM),
                None,
                None,
                false,
            ),
        ),
        (
            "three_stage_measured",
            wiener_plane_options(
                None,
                Some(WienerStrength::MEDIUM),
                Some(StabilizeStrength::LOW),
                None,
                None,
                false,
            ),
        ),
        (
            "asymmetric_luma_both_chroma_wiener",
            PlaneOptions {
                chroma_stabilize: Some(None),
                ..wiener_plane_options(
                    Some(4.0 / 255.0),
                    Some(WienerStrength::HIGH),
                    Some(StabilizeStrength::MEDIUM),
                    None,
                    Some(Some(WienerStrength::LOW)),
                    false,
                )
            },
        ),
    ];

    for (label, opts) in configs {
        let (streamed, _, span) = stream_with_grain(frame_layout, &opts, &clip);
        let mut denoiser = PlanarDenoiser::create(&opts, frame_layout).expect("create denoiser");

        // Shuffled seek targets covering middle, start, and end of clip.
        let targets = [span.behind + 2, 0, clip.len() - 1];
        let rendered = render_sequence(&mut denoiser, &clip, span, &targets);
        for (idx, &target) in targets.iter().enumerate() {
            assert_eq!(
                rendered[idx], streamed[target],
                "{label}: reseed target={target} must match streaming bit-identically"
            );
        }
    }
}

#[test]
fn wiener_reduces_temporal_flicker_while_preserving_sharp_1px_detail_and_cut_safety() {
    let frame_layout = layout();
    let count = 16_usize;
    let mut rng = 12345_u64;
    let cw = (WIDTH / 2) as usize;
    let ch = (HEIGHT / 2) as usize;

    let mut clip = Vec::with_capacity(count);
    for frame_idx in 0..count {
        let is_scene_b = frame_idx >= 8;
        let base_luma = if is_scene_b { 190.0_f32 } else { 90.0_f32 };
        let flicker = if !is_scene_b {
            if frame_idx % 2 == 0 { 2.5_f32 } else { -2.5_f32 }
        } else {
            0.0
        };
        let mut y_plane = vec![0_u8; (WIDTH * HEIGHT) as usize];

        for py in 0..HEIGHT as usize {
            for px in 0..WIDTH as usize {
                let hair = if !is_scene_b && px == 32 { 110.0_f32 } else { 0.0 };
                let noise = (lcg(&mut rng) - 0.5) * 6.0;
                y_plane[py * WIDTH as usize + px] =
                    (base_luma + flicker + hair + noise).round().clamp(16.0, 235.0) as u8;
            }
        }

        clip.push(Planes {
            y: y_plane,
            u: vec![128_u8; cw * ch],
            v: vec![128_u8; cw * ch],
        });
    }

    let sigma = Some(1.0 / 255.0);
    let plain_opts = wiener_plane_options(sigma, None, None, None, None, false);
    let wiener_opts = wiener_plane_options(sigma, Some(WienerStrength::HIGH), None, None, None, false);
    let (plain, _, _) = stream_with_grain(frame_layout, &plain_opts, &clip);
    let (wiener, _, _) = stream_with_grain(frame_layout, &wiener_opts, &clip);

    // Measure temporal flicker in static background region [4..24, 4..24] across Scene A frames 2..=6.
    let plain_flicker = background_temporal_diff(&plain);
    let wiener_flicker = background_temporal_diff(&wiener);
    assert!(
        plain_flicker > 0.0,
        "test premise: residual temporal flicker must survive NL4D (plain_flicker={plain_flicker})"
    );
    assert!(
        wiener_flicker < plain_flicker,
        "wiener must strictly reduce temporal flicker: wiener={wiener_flicker}, plain={plain_flicker}"
    );
    assert_ne!(
        wiener, plain,
        "enabling wiener must change filtered output vs (off, off)"
    );

    // Sharp 1-px vertical hair at x=32 in Scene A frame 4 remains sharp (> 80 levels above background).
    let hair_peak = f64::from(wiener[4].y[32 * WIDTH as usize + 32]);
    let bg_val = f64::from(wiener[4].y[32 * WIDTH as usize + 16]);
    assert!(
        hair_peak - bg_val > 80.0,
        "1-px hair contrast must stay sharp (> 80), got peak={hair_peak}, bg={bg_val}"
    );

    // Cut boundary frame 8 (Scene B, base 190) has zero Scene A ghosting at x=32.
    let cut_px = f64::from(wiener[8].y[32 * WIDTH as usize + 32]);
    let cut_bg = f64::from(wiener[8].y[32 * WIDTH as usize + 16]);
    assert!(
        (cut_px - cut_bg).abs() < 10.0,
        "scene cut frame 8 must have zero hair ghosting, got cut_px={cut_px}, cut_bg={cut_bg}"
    );
}

fn background_temporal_diff(frames: &[Planes]) -> f64 {
    let mut sum_sq = 0.0_f64;
    let mut samples = 0_usize;
    for pair in frames[2..=6].windows(2) {
        for py in 4..24_usize {
            for px in 4..24_usize {
                let diff = f64::from(pair[1].y[py * WIDTH as usize + px])
                    - f64::from(pair[0].y[py * WIDTH as usize + px]);
                sum_sq += diff * diff;
                samples += 1;
            }
        }
    }

    sum_sq / samples as f64
}
