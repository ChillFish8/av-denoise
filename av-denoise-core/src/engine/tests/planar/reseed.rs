use super::*;

/// The output of the frame at `target` after a reseed, as the host runs one.
///
/// A shifted-edge engine takes the frames behind the target as context and pushes the rest. A
/// repeated-edge engine takes every frame but the last as context.
fn reseed_at(engine: &mut Box<dyn Engine>, client: &GpuClient, clip: &[Planes], target: usize) -> Planes {
    let span = engine.window_span();
    let first = target - span.behind;
    let window = &clip[first..first + span.frame_count()];
    let context = match span.edges {
        EdgePadding::Shifted => span.behind,
        EdgePadding::Repeat => span.behind + span.ahead,
    };
    let dims = plane_dims(3, true);
    let mut outputs = Vec::new();

    engine.reset();
    for (index, frame) in window.iter().enumerate() {
        let handles = upload(client, frame);
        let planes = as_planes(&handles, &dims);

        if index < context {
            engine.push_context(&planes).expect("push_context");
            continue;
        }

        let ready = engine.push(&planes).expect("push");
        emit(engine, client, &dims, ready, &mut outputs);
    }

    outputs.pop().expect("a full window emits its target")
}

/// The frame a reseed targets, mid-clip with its whole window inside a clip of `frames`.
fn reseed_target(engine: &dyn Engine, frames: usize) -> usize {
    let span = engine.window_span();
    let target = frames / 2;
    let inside = target > span.behind && target + span.ahead + 1 < frames;
    assert!(inside, "test premise: {span:?} fits around frame {target}");

    target
}

#[test]
fn reseed_equals_streaming_for_luma_and_chroma() {
    let client = client();
    let clip = pan_planes(RESEED_FRAMES);
    let geometry = geometry(ChromaLayout::Yuv420);

    for spec in motion_and_chroma_only_specs(geometry) {
        let mut engine = build(&client, &spec).expect("build");
        let streamed = drive(&mut engine, &client, &clip, 0, true);
        let target = reseed_target(engine.as_ref(), clip.len());

        let reseeded = reseed_at(&mut engine, &client, &clip, target);

        assert_eq!(reseeded, streamed[target], "{spec:?}");
    }
}

#[test]
fn a_reseed_never_reads_stale_luma_motion() {
    let client = client();
    let clip = clip_of(RESEED_FRAMES);
    let other_clip: Vec<Planes> = clip.iter().rev().cloned().collect();
    let geometry = geometry(ChromaLayout::Yuv420);
    let dims = plane_dims(3, true);

    for spec in motion_and_chroma_only_specs(geometry) {
        let mut fresh = build(&client, &spec).expect("build");
        let target = reseed_target(fresh.as_ref(), clip.len());
        let expected = reseed_at(&mut fresh, &client, &clip, target);

        // A stream of other frames leaves its luma motion in the ring before the reseed.
        let mut engine = build(&client, &spec).expect("build");
        let mut outputs = Vec::new();
        for frame in &other_clip {
            let handles = upload(&client, frame);
            let planes = as_planes(&handles, &dims);
            let ready = engine.push(&planes).expect("push");
            emit(&mut engine, &client, &dims, ready, &mut outputs);
        }

        let reseeded = reseed_at(&mut engine, &client, &clip, target);

        assert_eq!(reseeded, expected, "{spec:?}");
    }
}

#[test]
fn mismatched_pass_settings_are_rejected() {
    let client = client();
    let geometry = geometry(ChromaLayout::Yuv420);
    let spec = EngineSpec::Nlmeans {
        luma: Some(nlmeans_pinned_algorithm()),
        chroma: Some(nlmeans_fast_algorithm()),
        geometry,
    };

    let result = build(&client, &spec);
    let Err(Error::InvalidOptions(message)) = result else {
        panic!("{spec:?} built with mismatched motion settings");
    };

    assert!(
        message.contains("takes its motion from the luma pass"),
        "{message}"
    );
}

#[test]
fn greyscale_builds_no_ring() {
    let client = client();
    let gray = geometry(ChromaLayout::Gray);
    let yuv = geometry(ChromaLayout::Yuv420);
    let [nl4d_gray, _] = specs(gray, true, false);
    let [nl4d_luma, _] = specs(yuv, true, false);
    let [nl4d_chroma, _] = specs(yuv, false, true);
    let nlmeans_chroma_without_motion = fast_spec(yuv, false, true);
    let [nl4d_both, nlmeans_both] = specs(yuv, true, true);
    let nlmeans_without_motion = fast_spec(yuv, true, true);
    let nlmeans_chroma = without_luma(nlmeans_both);

    assert!(
        build_luma_motion_ring(&client, &nl4d_gray)
            .expect("ring")
            .is_none()
    );
    assert!(
        build_luma_motion_ring(&client, &nl4d_luma)
            .expect("ring")
            .is_none()
    );
    assert!(
        build_luma_motion_ring(&client, &nlmeans_without_motion)
            .expect("ring")
            .is_none()
    );
    assert!(
        build_luma_motion_ring(&client, &nlmeans_chroma_without_motion)
            .expect("ring")
            .is_none()
    );
    assert!(
        build_luma_motion_ring(&client, &nl4d_both)
            .expect("ring")
            .is_some()
    );
    assert!(
        build_luma_motion_ring(&client, &nlmeans_both)
            .expect("ring")
            .is_some()
    );
    assert!(
        build_luma_motion_ring(&client, &nl4d_chroma)
            .expect("ring")
            .is_some()
    );
    assert!(
        build_luma_motion_ring(&client, &nlmeans_chroma)
            .expect("ring")
            .is_some()
    );
}

/// Checks a merged engine cleaning one plane group matches its pass engine there, and that the
/// other group comes out as the source of the same frame.
///
/// It runs a context-led stream and then a scene-start stream on the same engines.
fn assert_passes_through(client: &GpuClient, spec: &EngineSpec, clean_luma: bool) {
    let clip = clip();
    let (cleaned_frames, luma_first) = if clean_luma {
        (luma_of(&clip), true)
    } else {
        (chroma_of(&clip), false)
    };
    let mut pass_engine = seeded_pass(client, spec, clean_luma, &clip);
    let mut engine = build(client, spec).expect("build");

    for context in [CONTEXT_FRAMES, 0] {
        let expected = drive(&mut pass_engine, client, &cleaned_frames, context, luma_first);
        let merged = drive(&mut engine, client, &clip, context, true);

        assert_eq!(merged.len(), expected.len(), "{spec:?}");
        if context > 0 {
            assert!(
                merged.len() > FRAMES - context,
                "{spec:?} emitted no context frames"
            );
        }

        // The outputs are the clip's last frames in order.
        let first = FRAMES - merged.len();
        for (index, frame) in merged.iter().enumerate() {
            let source = &clip[first + index];
            if clean_luma {
                assert_eq!(frame[0], expected[index][0], "{spec:?} frame {index} luma");
                assert_eq!(frame[1..], source[1..], "{spec:?} frame {index} chroma");
            } else {
                assert_eq!(frame[0], source[0], "{spec:?} frame {index} luma");
                assert_eq!(frame[1..], expected[index][..], "{spec:?} frame {index} chroma");
            }
        }
    }
}

#[test]
fn an_uncleaned_plane_comes_out_unchanged() {
    let client = client();
    let geometry = geometry(ChromaLayout::Yuv420);

    for spec in specs(geometry, true, false) {
        assert_passes_through(&client, &spec, true);
    }

    // A chroma pass that compensates motion takes it from a luma guide, so only the fast one, which
    // follows no motion, matches its pass engine.
    let chroma_without_motion = fast_spec(geometry, false, true);
    assert_passes_through(&client, &chroma_without_motion, false);
}
