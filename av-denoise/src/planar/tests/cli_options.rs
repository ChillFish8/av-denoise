use av_denoise_core::{
    Nl4dOptions,
    NlmeansAlgorithm,
    NlmeansHqOptions,
    NlmeansOptions,
    StabilizeSmoothing,
    StabilizeStrength,
};

use super::*;

fn layout() -> FrameLayout {
    FrameLayout {
        width: 16,
        height: 16,
        subsampling: Subsampling::Yuv420,
        depth: Depth::Eight,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

/// A `PlaneOptions` with every field other than the four arguments at a neutral default.
fn base_options(
    mode: DenoisingMode,
    algorithm: Algorithm,
    luma_strength: Option<f32>,
    chroma_strength: Option<f32>,
) -> PlaneOptions {
    PlaneOptions {
        accelerators: vec![],
        device: Device::Default,
        intent: ChannelIntent::LumaChroma,
        mode,
        algorithm,
        luma_strength,
        chroma_strength,
        luma_lambda_ht: None,
        chroma_lambda_ht: None,
        luma_sigma_scale: None,
        chroma_sigma_scale: None,
        luma_lambda_ht_scale: None,
        chroma_lambda_ht_scale: None,
        luma_wiener: None,
        chroma_wiener: None,
        luma_stabilize: None,
        chroma_stabilize: None,
        luma_stabilize_smoothing: None,
        chroma_stabilize_smoothing: None,
        tuning: TuningMode::Off,
        deterministic: false,
    }
}

/// The luma and chroma nlmeans options `plane_options` resolves to.
fn nlmeans_planes(plane_options: &PlaneOptions) -> (NlmeansAlgorithm, NlmeansAlgorithm) {
    let spec = plane_spec(plane_options, layout());
    let EngineSpec::Nlmeans {
        luma: Some(luma),
        chroma: Some(chroma),
        ..
    } = spec
    else {
        panic!("expected an nlmeans spec cleaning both plane groups, got {spec:?}");
    };

    (luma, chroma)
}

/// The luma and chroma nl4d options `plane_options` resolves to.
fn nl4d_planes(plane_options: &PlaneOptions) -> (Nl4dOptions, Nl4dOptions) {
    let spec = plane_spec(plane_options, layout());
    let EngineSpec::Nl4d {
        luma: Some(luma),
        chroma: Some(chroma),
        ..
    } = spec
    else {
        panic!("expected an nl4d spec cleaning both plane groups, got {spec:?}");
    };

    (luma, chroma)
}

fn expect_fast(algorithm: NlmeansAlgorithm) -> NlmeansOptions {
    match algorithm {
        NlmeansAlgorithm::Fast(options) => options,
        other => panic!("expected the fast nlmeans path, got {other:?}"),
    }
}

#[test]
fn luma_strength_alone_overrides_only_the_luma_plane() {
    let algorithm = Algorithm::default();
    let plane_options = base_options(DenoisingMode::Spacial, algorithm, Some(0.7), None);

    let (luma_algorithm, chroma_algorithm) = nlmeans_planes(&plane_options);
    let luma = expect_fast(luma_algorithm);
    let chroma = expect_fast(chroma_algorithm);

    assert!(
        matches!(luma.tuning.strength, Some(strength) if (strength - 0.7).abs() < f32::EPSILON),
        "expected luma tuning.strength = Some(0.7), got {:?}",
        luma.tuning.strength
    );
    assert_eq!(
        chroma.tuning.strength, None,
        "chroma plane should carry no override so the table default applies"
    );
}

#[test]
fn both_per_plane_strengths_set_independently() {
    let algorithm = Algorithm::default();
    let plane_options = base_options(DenoisingMode::Spacial, algorithm, Some(0.7), Some(0.3));

    let (luma_algorithm, chroma_algorithm) = nlmeans_planes(&plane_options);
    let luma = expect_fast(luma_algorithm);
    let chroma = expect_fast(chroma_algorithm);

    assert!(
        matches!(luma.tuning.strength, Some(strength) if (strength - 0.7).abs() < f32::EPSILON),
        "expected luma tuning.strength = Some(0.7), got {:?}",
        luma.tuning.strength
    );
    assert!(
        matches!(chroma.tuning.strength, Some(strength) if (strength - 0.3).abs() < f32::EPSILON),
        "expected chroma tuning.strength = Some(0.3), got {:?}",
        chroma.tuning.strength
    );
}

#[test]
fn no_overrides_hq_leaves_strength_to_the_per_plane_table() {
    let hq_options = NlmeansHqOptions::default();
    let plane_options = base_options(
        DenoisingMode::Temporal { radius: 4 },
        Algorithm::NlmeansHq(hq_options),
        None,
        None,
    );

    let (luma, chroma) = nlmeans_planes(&plane_options);

    for (name, algorithm) in [("luma", luma), ("chroma", chroma)] {
        let NlmeansAlgorithm::Hq(hq) = algorithm else {
            panic!("expected HQ nlmeans for {name}, got {algorithm:?}");
        };

        assert_eq!(hq.nlm.mode, DenoisingMode::Temporal { radius: 4 });
        assert_eq!(
            hq.nlm.tuning.strength, None,
            "{name} should use the calibrated table"
        );
    }
}

#[test]
fn the_spec_follows_the_layouts_chroma_planes() {
    let plane_options = base_options(DenoisingMode::Spacial, Algorithm::default(), None, None);
    let layouts = [
        (Subsampling::Yuv420, ChromaLayout::Yuv420),
        (Subsampling::Yuv422, ChromaLayout::Yuv422),
        (Subsampling::Yuv444, ChromaLayout::Yuv444),
    ];

    for (subsampling, chroma) in layouts {
        let frame_layout = FrameLayout {
            subsampling,
            ..layout()
        };
        let spec = plane_spec(&plane_options, frame_layout);

        assert_eq!(spec.geometry().chroma, chroma);
    }
}

#[test]
fn the_spec_carries_the_layouts_chroma_siting() {
    let plane_options = base_options(DenoisingMode::Spacial, Algorithm::default(), None, None);
    let sitings = [
        ChromaSiting::Left,
        ChromaSiting::Center,
        ChromaSiting::TopLeft,
        ChromaSiting::Unknown,
    ];

    for siting in sitings {
        let frame_layout = FrameLayout {
            chroma_siting: siting,
            ..layout()
        };
        let spec = plane_spec(&plane_options, frame_layout);

        assert_eq!(spec.geometry().chroma_siting, siting);
    }
}

#[test]
fn the_spec_carries_the_layouts_range() {
    let plane_options = base_options(DenoisingMode::Spacial, Algorithm::default(), None, None);

    for full_range in [false, true] {
        let frame_layout = FrameLayout {
            full_range,
            ..layout()
        };
        let spec = plane_spec(&plane_options, frame_layout);

        assert_eq!(spec.geometry().full_range, full_range);
    }
}

/// A `PlaneOptions` running `Algorithm::Nl4d` with only the two `lambda_ht` overrides set.
fn nl4d_options(luma_lambda_ht: Option<f32>, chroma_lambda_ht: Option<f32>) -> PlaneOptions {
    let default_nl4d = Nl4dOptions::default();

    PlaneOptions {
        accelerators: vec![],
        device: Device::Default,
        intent: ChannelIntent::LumaChroma,
        mode: DenoisingMode::Temporal { radius: 2 },
        algorithm: Algorithm::Nl4d(default_nl4d),
        luma_strength: None,
        chroma_strength: None,
        luma_lambda_ht,
        chroma_lambda_ht,
        luma_sigma_scale: None,
        chroma_sigma_scale: None,
        luma_lambda_ht_scale: None,
        chroma_lambda_ht_scale: None,
        luma_wiener: None,
        chroma_wiener: None,
        luma_stabilize: None,
        chroma_stabilize: None,
        luma_stabilize_smoothing: None,
        chroma_stabilize_smoothing: None,
        tuning: TuningMode::Off,
        deterministic: false,
    }
}

#[test]
fn luma_lambda_ht_alone_overrides_only_the_luma_instance_for_nl4d() {
    let plane_options = nl4d_options(Some(4.0), None);
    let default_lambda_ht = Nl4dOptions::default().lambda_ht;

    let (luma, chroma) = nl4d_planes(&plane_options);

    assert!((luma.lambda_ht.unwrap() - 4.0).abs() < f32::EPSILON);
    assert_eq!(
        chroma.lambda_ht, default_lambda_ht,
        "chroma should stay unresolved here (None), deferred to its own per-plane \
         default at construction, got {:?}",
        chroma.lambda_ht
    );
}

#[test]
fn chroma_lambda_ht_alone_overrides_only_the_chroma_instance_for_nl4d() {
    let plane_options = nl4d_options(None, Some(4.0));
    let default_lambda_ht = Nl4dOptions::default().lambda_ht;

    let (luma, chroma) = nl4d_planes(&plane_options);

    assert_eq!(
        luma.lambda_ht, default_lambda_ht,
        "luma should stay unresolved here (None), deferred to its own per-plane \
         default at construction, got {:?}",
        luma.lambda_ht
    );
    assert!((chroma.lambda_ht.unwrap() - 4.0).abs() < f32::EPSILON);
}

#[test]
fn both_planes_lambda_ht_set_independently_for_nl4d() {
    let plane_options = nl4d_options(Some(2.0), Some(3.5));

    let (luma, chroma) = nl4d_planes(&plane_options);

    assert!((luma.lambda_ht.unwrap() - 2.0).abs() < f32::EPSILON);
    assert!((chroma.lambda_ht.unwrap() - 3.5).abs() < f32::EPSILON);

    // Every other field stays shared between the two instances even though lambda_ht diverges.
    assert_eq!(luma.spatial_radius, chroma.spatial_radius);
    assert!((luma.c_min - chroma.c_min).abs() < f32::EPSILON);
}

#[test]
fn unset_nl4d_overrides_stay_unresolved_for_both_planes() {
    let plane_options = nl4d_options(None, None);

    let (luma, chroma) = nl4d_planes(&plane_options);

    // Neither plane has anything set, so both stay unresolved at this layer.
    assert_eq!(luma.lambda_ht, None);
    assert_eq!(chroma.lambda_ht, None);
}

#[test]
fn unset_scale_overrides_keep_the_shared_nl4d_scales() {
    let shared = Nl4dOptions {
        sigma_scale: 1.2,
        lambda_ht_scale: 0.9,
        ..Nl4dOptions::default()
    };
    let plane_options = PlaneOptions {
        algorithm: Algorithm::Nl4d(shared),
        ..nl4d_options(None, None)
    };

    let (luma, chroma) = nl4d_planes(&plane_options);

    for plane in [luma, chroma] {
        assert_eq!(plane.sigma_scale, 1.2);
        assert_eq!(plane.lambda_ht_scale, 0.9);
    }
}

#[test]
fn luma_scale_overrides_replace_only_the_luma_scales_for_nl4d() {
    let shared = Nl4dOptions {
        sigma_scale: 1.2,
        lambda_ht_scale: 0.9,
        ..Nl4dOptions::default()
    };
    let plane_options = PlaneOptions {
        algorithm: Algorithm::Nl4d(shared),
        luma_sigma_scale: Some(1.5),
        luma_lambda_ht_scale: Some(1.1),
        ..nl4d_options(None, None)
    };

    let (luma, chroma) = nl4d_planes(&plane_options);

    assert_eq!(luma.sigma_scale, 1.5);
    assert_eq!(luma.lambda_ht_scale, 1.1);
    assert_eq!(chroma.sigma_scale, 1.2);
    assert_eq!(chroma.lambda_ht_scale, 0.9);
}

#[test]
fn chroma_scale_overrides_replace_only_the_chroma_scales_for_nl4d() {
    let plane_options = PlaneOptions {
        chroma_sigma_scale: Some(0.8),
        chroma_lambda_ht_scale: Some(1.3),
        ..nl4d_options(None, None)
    };
    let defaults = Nl4dOptions::default();

    let (luma, chroma) = nl4d_planes(&plane_options);

    assert_eq!(luma.sigma_scale, defaults.sigma_scale);
    assert_eq!(luma.lambda_ht_scale, defaults.lambda_ht_scale);
    assert_eq!(chroma.sigma_scale, 0.8);
    assert_eq!(chroma.lambda_ht_scale, 1.3);
}

#[test]
fn sigma_scale_overrides_set_each_plane_for_hq() {
    let mut hq_options = NlmeansHqOptions::default();
    hq_options.hq.sigma_scale = 1.2;
    let algorithm = Algorithm::NlmeansHq(hq_options);
    let plane_options = PlaneOptions {
        luma_sigma_scale: Some(1.4),
        ..base_options(DenoisingMode::Temporal { radius: 2 }, algorithm, None, None)
    };

    let (luma, chroma) = nlmeans_planes(&plane_options);
    let NlmeansAlgorithm::Hq(luma_hq) = luma else {
        panic!("expected HQ nlmeans for luma, got {luma:?}");
    };
    let NlmeansAlgorithm::Hq(chroma_hq) = chroma else {
        panic!("expected HQ nlmeans for chroma, got {chroma:?}");
    };

    assert_eq!(luma_hq.hq.sigma_scale, 1.4);
    assert_eq!(chroma_hq.hq.sigma_scale, 1.2);
}

#[test]
fn stabilize_reaches_both_nl4d_planes() {
    let shared = Nl4dOptions {
        stabilize: Some(StabilizeStrength::HIGH),
        ..Nl4dOptions::default()
    };
    let plane_options = PlaneOptions {
        algorithm: Algorithm::Nl4d(shared),
        ..nl4d_options(None, None)
    };

    let (luma, chroma) = nl4d_planes(&plane_options);

    assert_eq!(luma.stabilize, Some(StabilizeStrength::HIGH));
    assert_eq!(chroma.stabilize, Some(StabilizeStrength::HIGH));
}

#[test]
fn stabilize_smoothing_reaches_both_nl4d_planes() {
    let smoothing = StabilizeSmoothing::new(6).expect("level 6");
    let shared = Nl4dOptions {
        stabilize: Some(StabilizeStrength::HIGH),
        stabilize_smoothing: smoothing,
        ..Nl4dOptions::default()
    };
    let plane_options = PlaneOptions {
        algorithm: Algorithm::Nl4d(shared),
        ..nl4d_options(None, None)
    };

    let (luma, chroma) = nl4d_planes(&plane_options);

    assert_eq!(luma.stabilize_smoothing, smoothing);
    assert_eq!(chroma.stabilize_smoothing, smoothing);
}

#[test]
fn per_plane_stabilize_truth_table_through_plane_options_and_max_held_frames() {
    let smooth_five = StabilizeSmoothing::new(5).expect("level 5");
    let frame_layout = layout();

    let unstabilised = PlaneOptions {
        mode: DenoisingMode::Temporal { radius: 2 },
        algorithm: Algorithm::Nl4d(Nl4dOptions::default()),
        ..nl4d_options(None, None)
    };
    let chroma_only_stab = PlaneOptions {
        mode: DenoisingMode::Temporal { radius: 2 },
        algorithm: Algorithm::Nl4d(Nl4dOptions::default()),
        chroma_stabilize: Some(Some(StabilizeStrength::HIGH)),
        chroma_stabilize_smoothing: Some(smooth_five),
        ..nl4d_options(None, None)
    };

    assert!(chroma_only_stab.validate_stabilize().is_ok());
    let (luma, chroma) = nl4d_planes(&chroma_only_stab);
    assert_eq!(luma.stabilize, None);
    assert_eq!(luma.stabilize_smoothing, StabilizeSmoothing::OFF);
    assert_eq!(chroma.stabilize, Some(StabilizeStrength::HIGH));
    assert_eq!(chroma.stabilize_smoothing, smooth_five);
    assert_eq!(
        chroma_only_stab.max_held_frames(frame_layout),
        unstabilised.max_held_frames(frame_layout) + 2,
        "chroma-only stabilize must report 3R + L held frames"
    );

    let luma_forced_off = PlaneOptions {
        mode: DenoisingMode::Temporal { radius: 2 },
        algorithm: Algorithm::Nl4d(Nl4dOptions {
            stabilize: Some(StabilizeStrength::HIGH),
            stabilize_smoothing: smooth_five,
            ..Nl4dOptions::default()
        }),
        luma_stabilize: Some(None),
        ..nl4d_options(None, None)
    };
    assert!(luma_forced_off.validate_stabilize().is_ok());
    let (luma, chroma) = nl4d_planes(&luma_forced_off);
    assert_eq!(luma.stabilize, None);
    assert_eq!(luma.stabilize_smoothing, StabilizeSmoothing::OFF);
    assert_eq!(chroma.stabilize, Some(StabilizeStrength::HIGH));
    assert_eq!(chroma.stabilize_smoothing, smooth_five);

    let invalid = PlaneOptions {
        mode: DenoisingMode::Temporal { radius: 2 },
        algorithm: Algorithm::Nl4d(Nl4dOptions::default()),
        chroma_stabilize_smoothing: Some(smooth_five),
        ..nl4d_options(None, None)
    };
    let err = invalid
        .validate_stabilize()
        .expect_err("dead chroma smoothing must fail");
    assert!(err.to_string().contains("chroma_stabilize_smoothing"), "{err}");

    // HostDenoiser::create_with must fail fast before GPU init even with empty accelerators.
    let host_options = invalid.denoiser_options(frame_layout);
    let result = HostDenoiser::create(&[], &Device::Default, 16, 16, host_options);
    assert!(
        matches!(
            result,
            Err(DenoiserError::Engine(av_denoise_core::Error::InvalidOptions(_)))
        ),
        "HostDenoiser::create must fail fast with InvalidOptions before NoAcceleratorAvailable"
    );
}

#[test]
fn luma_and_chroma_wiener_overrides_inherit_force_off_and_override() {
    use av_denoise_core::WienerStrength;

    let frame_layout = layout();

    let base = PlaneOptions {
        mode: DenoisingMode::Temporal { radius: 2 },
        algorithm: Algorithm::Nl4d(Nl4dOptions::default()),
        ..nl4d_options(None, None)
    };
    let inherited = PlaneOptions {
        mode: DenoisingMode::Temporal { radius: 2 },
        algorithm: Algorithm::Nl4d(Nl4dOptions {
            wiener: Some(WienerStrength::MEDIUM),
            ..Nl4dOptions::default()
        }),
        ..nl4d_options(None, None)
    };
    let (luma, chroma) = nl4d_planes(&inherited);
    assert_eq!(luma.wiener, Some(WienerStrength::MEDIUM));
    assert_eq!(chroma.wiener, Some(WienerStrength::MEDIUM));
    assert_eq!(
        inherited.max_held_frames(frame_layout),
        base.max_held_frames(frame_layout) + 2,
        "shared wiener must report 3R + L held frames"
    );

    let asymmetric = PlaneOptions {
        mode: DenoisingMode::Temporal { radius: 2 },
        algorithm: Algorithm::Nl4d(Nl4dOptions {
            wiener: Some(WienerStrength::MEDIUM),
            stabilize: Some(StabilizeStrength::LOW),
            ..Nl4dOptions::default()
        }),
        luma_wiener: Some(None),
        chroma_wiener: Some(Some(WienerStrength::VERY_HIGH)),
        ..nl4d_options(None, None)
    };
    let (luma, chroma) = nl4d_planes(&asymmetric);
    assert_eq!(luma.wiener, None, "Some(None) forces luma wiener off");
    assert_eq!(
        chroma.wiener,
        Some(WienerStrength::VERY_HIGH),
        "Some(Some(s)) overrides chroma wiener"
    );
    assert_eq!(
        asymmetric.max_held_frames(frame_layout),
        base.max_held_frames(frame_layout) + 4,
        "2-stage chroma must report 4R + L held frames"
    );
}
