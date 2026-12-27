use std::fmt::Debug;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

use super::*;
use crate::engine::PlaneSource;
use crate::engine::planar::{GRAY_WARNING, stream_warning};
use crate::nl4d::{StabilizeSmoothing, StabilizeStrength};

#[test]
fn timing_lists_each_pass_the_engine_runs() {
    let client = client();
    let clip = clip();
    let geometry = geometry(ChromaLayout::Yuv420);
    let [both, _] = specs(geometry, true, true);
    let [luma_only, _] = specs(geometry, true, false);
    let [chroma_only, _] = specs(geometry, false, true);

    let mut warmup = build(&client, &both).expect("build warmup");
    drive(&mut warmup, &client, &clip, 0, true);

    let mut engine = build(&client, &both).expect("build");
    engine.sample_device_time(1);
    drive(&mut engine, &client, &clip, 0, true);
    let timing = engine.timing();
    assert!(timing.luma.is_some());
    let both_chroma = timing.chroma.expect("chroma timing");

    let mut engine = build(&client, &luma_only).expect("build");
    let timing = engine.timing();
    assert!(timing.luma.is_some());
    assert!(timing.chroma.is_none());

    // The luma guide of a chroma only run cleans no plane, so its time goes to chroma.
    let mut engine = build(&client, &chroma_only).expect("build");
    engine.sample_device_time(1);
    drive(&mut engine, &client, &clip, 0, true);
    let timing = engine.timing();
    assert!(timing.luma.is_none());

    let guided_chroma = timing.chroma.expect("chroma timing");
    assert_eq!(guided_chroma.device_samples, both_chroma.device_samples);
    assert!(
        guided_chroma.device_time > both_chroma.device_time,
        "the guide's time is in chroma, got {guided_chroma:?} against {both_chroma:?}"
    );
}

#[test]
fn a_gray_engine_runs_the_luma_pass_alone() {
    let client = client();
    let clip = clip();
    let luma_frames = luma_of(&clip);
    let geometry = geometry(ChromaLayout::Gray);

    for spec in specs(geometry, true, false) {
        let (_, chroma_pass) = spec.passes();
        assert!(chroma_pass.is_none(), "{spec:?}");

        let mut luma_engine = seeded_pass(&client, &spec, true, &clip);
        let expected = drive(&mut luma_engine, &client, &luma_frames, 0, true);

        let mut engine = build(&client, &spec).expect("build");
        let merged = drive(&mut engine, &client, &luma_frames, 0, true);

        assert_eq!(merged, expected, "{spec:?}");
    }
}

#[test]
fn a_spec_without_passes_is_rejected() {
    let client = client();
    let geometry = geometry(ChromaLayout::Yuv420);

    for spec in specs(geometry, false, false) {
        let result = build(&client, &spec);
        assert!(matches!(result, Err(Error::InvalidOptions(_))), "{spec:?}");
    }
}

#[test]
fn a_chroma_pass_on_gray_is_rejected() {
    let client = client();
    let geometry = geometry(ChromaLayout::Gray);

    for spec in specs(geometry, true, true) {
        let result = build(&client, &spec);
        assert!(matches!(result, Err(Error::InvalidGeometry(_))), "{spec:?}");
    }
}

#[test]
fn a_chroma_plane_below_the_patch_size_is_rejected() {
    let client = client();
    let geometry = Geometry {
        width: 14,
        ..geometry(ChromaLayout::Yuv420)
    };
    let [spec, _] = specs(geometry, true, true);

    let (_, chroma_pass) = spec.passes();
    let chroma_pass = chroma_pass.expect("the spec cleans chroma");
    let kernels = EngineKernels::default();
    let pass_result = build_pass(&client, &chroma_pass, kernels, None, false, false, false);
    let Err(Error::InvalidGeometry(expected)) = pass_result else {
        panic!("the chroma pass engine accepted a 7 sample wide plane");
    };

    let result = build(&client, &spec);
    let Err(Error::InvalidGeometry(message)) = result else {
        panic!("the merged engine accepted a 7 sample wide chroma plane");
    };
    assert_eq!(message, expected);
}

/// One frame's planes, uploaded on request, remembering which planes each request asked for.
struct RecordingSource<'a> {
    client: &'a GpuClient,
    frame: &'a Planes,
    requests: Vec<Range<usize>>,
}

impl PlaneSource for RecordingSource<'_> {
    fn upload(&mut self, planes: Range<usize>) -> Result<Vec<GpuBuffer>, Error> {
        self.requests.push(planes.clone());

        let mut uploaded = Vec::with_capacity(planes.len());
        for plane in &self.frame[planes] {
            let buffer = self.client.upload(plane)?;
            uploaded.push(buffer);
        }

        Ok(uploaded)
    }
}

/// Pushes `frames` through [Engine::push_from], then the tail, returning the output and every
/// frame's upload requests.
fn drive_from(
    engine: &mut Box<dyn Engine>,
    client: &GpuClient,
    frames: &[Planes],
) -> (Vec<Planes>, Vec<Vec<Range<usize>>>) {
    let dims = plane_dims(frames[0].len(), true);
    let mut outputs = Vec::new();
    let mut requests = Vec::new();

    for frame in frames {
        let mut source = RecordingSource {
            client,
            frame,
            requests: Vec::new(),
        };
        let ready = engine.push_from(&mut source).expect("push_from");
        requests.push(source.requests);
        emit(engine, client, &dims, ready, &mut outputs);
    }

    let tail = engine.finish().expect("finish");
    emit(engine, client, &dims, tail, &mut outputs);

    (outputs, requests)
}

#[test]
fn push_from_matches_push_and_uploads_luma_first_when_a_pass_needs_it() {
    let client = client();
    let clip = clip();
    let geometry = geometry(ChromaLayout::Yuv420);
    let cases = [(true, true), (true, false), (false, true)];

    // nl4d and HQ nlmeans always track motion, so their camera model fit asks for luma first.
    let mut checks = Vec::new();
    for (luma, chroma) in cases {
        let tracked = specs(geometry, luma, chroma).map(|spec| (spec, true));
        checks.extend(tracked);

        let fast = fast_spec(geometry, luma, chroma);
        checks.push((fast, luma));
    }

    for (spec, luma_first) in checks {
        let mut pushed = build(&client, &spec).expect("build");
        let expected = drive(&mut pushed, &client, &clip, 0, true);

        let mut staged = build(&client, &spec).expect("build");
        let (actual, requests) = drive_from(&mut staged, &client, &clip);

        assert_eq!(actual, expected, "{spec:?}");

        let order = if luma_first { [0..1, 1..3] } else { [1..3, 0..1] };
        for frame_requests in requests {
            assert_eq!(frame_requests, order, "{spec:?}");
        }
    }
}

#[test]
fn push_from_rejects_a_plane_of_the_wrong_size_before_any_pass_moves() {
    let client = client();
    let geometry = geometry(ChromaLayout::Yuv420);
    let [nl4d_spec, _] = specs(geometry, true, true);
    let pinned_spec = EngineSpec::Nlmeans {
        luma: Some(nlmeans_pinned_algorithm()),
        chroma: Some(nlmeans_pinned_algorithm()),
        geometry,
    };

    for spec in [nl4d_spec, pinned_spec] {
        let mut engine = build(&client, &spec).expect("build");
        let short_luma = vec![0u8; 4];
        let frame = vec![short_luma, vec![0u8; 16], vec![0u8; 16]];
        let mut source = RecordingSource {
            client: &client,
            frame: &frame,
            requests: Vec::new(),
        };

        let result = engine.push_from(&mut source);

        assert!(
            matches!(result, Err(Error::PlaneMismatch(_))),
            "{spec:?}: {result:?}"
        );
        let luma_only = 0..1;
        assert_eq!(source.requests.len(), 1, "{spec:?}: chroma is never asked for");
        assert_eq!(source.requests[0], luma_only, "{spec:?}");
    }
}

/// Counts the warnings logged with one message.
struct WarningCounter {
    message: &'static str,
    count: Arc<AtomicUsize>,
}

/// Reads an event's message.
#[derive(Default)]
struct MessageVisitor {
    message: String,
}

impl Visit for MessageVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        if field.name() == "message" {
            self.message = format!("{value:?}");
        }
    }
}

impl Subscriber for WarningCounter {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        if *event.metadata().level() != Level::WARN {
            return;
        }

        let mut visitor = MessageVisitor::default();
        event.record(&mut visitor);
        if visitor.message == self.message {
            self.count.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

#[test]
fn only_gray_frames_have_a_stream_warning() {
    let gray = geometry(ChromaLayout::Gray);
    let yuv = geometry(ChromaLayout::Yuv420);

    assert_eq!(stream_warning(&gray), Some(GRAY_WARNING));
    assert_eq!(stream_warning(&yuv), None);
}

#[test]
fn a_gray_engine_warns_once_per_stream() {
    let client = client();
    let clip = clip();
    let luma_frames = luma_of(&clip);
    let geometry = geometry(ChromaLayout::Gray);
    let [spec, _] = specs(geometry, true, false);
    let count = Arc::new(AtomicUsize::new(0));
    let counter = WarningCounter {
        message: GRAY_WARNING,
        count: Arc::clone(&count),
    };

    tracing::subscriber::with_default(counter, || {
        let mut engine = build(&client, &spec).expect("build");
        let mut quiet = spec.build_quiet(&client, default_kernels).expect("build");
        assert_eq!(count.load(Ordering::SeqCst), 0, "building logs nothing");

        drive(&mut engine, &client, &luma_frames, 0, true);
        drive(&mut quiet, &client, &luma_frames, 0, true);
        assert_eq!(count.load(Ordering::SeqCst), 1, "one stream");

        drive(&mut engine, &client, &luma_frames, CONTEXT_FRAMES, true);
        assert_eq!(count.load(Ordering::SeqCst), 2, "a second stream after finish");

        let handles = upload(&client, &luma_frames[0]);
        let dims = plane_dims(1, true);
        let planes = as_planes(&handles, &dims);
        engine.push(&planes).expect("push");
        engine.reset();
        engine.push(&planes).expect("push");
        assert_eq!(count.load(Ordering::SeqCst), 4, "a stream each side of the reset");
    });
}

fn nl4d_with_stabilize(
    temporal_radius: u32,
    sigma: Option<f32>,
    stabilize: Option<StabilizeStrength>,
    stabilize_smoothing: StabilizeSmoothing,
) -> Nl4dOptions {
    Nl4dOptions {
        temporal_radius,
        sigma,
        stabilize,
        stabilize_smoothing,
        ..Nl4dOptions::default()
    }
}

#[test]
fn nl4d_spec_accepts_asymmetric_and_mixed_stabilize_settings() {
    let geometry = geometry(ChromaLayout::Yuv420);
    let smooth_six = StabilizeSmoothing::new(6).expect("level 6");

    for sigma in [None, Some(3.0 / 255.0)] {
        let unstabilised = EngineSpec::Nl4d {
            luma: Some(nl4d_with_stabilize(2, sigma, None, StabilizeSmoothing::OFF)),
            chroma: Some(nl4d_with_stabilize(2, sigma, None, StabilizeSmoothing::OFF)),
            geometry,
        };
        let both = EngineSpec::Nl4d {
            luma: Some(nl4d_with_stabilize(
                2,
                sigma,
                Some(StabilizeStrength::HIGH),
                StabilizeSmoothing::OFF,
            )),
            chroma: Some(nl4d_with_stabilize(
                2,
                sigma,
                Some(StabilizeStrength::HIGH),
                StabilizeSmoothing::OFF,
            )),
            geometry,
        };
        let luma_only_stab = EngineSpec::Nl4d {
            luma: Some(nl4d_with_stabilize(
                2,
                sigma,
                Some(StabilizeStrength::HIGH),
                StabilizeSmoothing::OFF,
            )),
            chroma: Some(nl4d_with_stabilize(2, sigma, None, StabilizeSmoothing::OFF)),
            geometry,
        };
        let chroma_only_stab = EngineSpec::Nl4d {
            luma: Some(nl4d_with_stabilize(2, sigma, None, StabilizeSmoothing::OFF)),
            chroma: Some(nl4d_with_stabilize(
                2,
                sigma,
                Some(StabilizeStrength::HIGH),
                StabilizeSmoothing::OFF,
            )),
            geometry,
        };
        let mixed = EngineSpec::Nl4d {
            luma: Some(nl4d_with_stabilize(
                2,
                sigma,
                Some(StabilizeStrength::VERY_LOW),
                StabilizeSmoothing::OFF,
            )),
            chroma: Some(nl4d_with_stabilize(
                2,
                sigma,
                Some(StabilizeStrength::HIGH),
                smooth_six,
            )),
            geometry,
        };

        assert!(unstabilised.validate().is_ok(), "unstabilised sigma={sigma:?}");
        assert!(both.validate().is_ok(), "both sigma={sigma:?}");

        let expected_span = both.window_span();
        let expected_held = both.max_held_frames();
        assert_eq!(
            expected_held,
            unstabilised.max_held_frames() + 2,
            "stabilised spec adds +R latency"
        );

        for (label, spec) in [
            ("luma_only_stab", luma_only_stab),
            ("chroma_only_stab", chroma_only_stab),
            ("mixed", mixed),
        ] {
            assert!(spec.validate().is_ok(), "{label} sigma={sigma:?} must validate");
            assert_eq!(
                spec.window_span(),
                expected_span,
                "{label} sigma={sigma:?} window_span"
            );
            assert_eq!(
                spec.max_held_frames(),
                expected_held,
                "{label} sigma={sigma:?} max_held_frames"
            );
        }
    }
}

#[test]
fn nl4d_spec_still_rejects_mismatched_radius_lookahead_and_dead_smoothing() {
    let geometry = geometry(ChromaLayout::Yuv420);
    let smooth_five = StabilizeSmoothing::new(5).expect("level 5");

    let mismatched_radius = EngineSpec::Nl4d {
        luma: Some(nl4d_with_stabilize(1, None, None, StabilizeSmoothing::OFF)),
        chroma: Some(nl4d_with_stabilize(2, None, None, StabilizeSmoothing::OFF)),
        geometry,
    };
    assert!(
        matches!(mismatched_radius.validate(), Err(Error::InvalidOptions(_))),
        "mismatched temporal_radius must fail"
    );

    let mismatched_lookahead = EngineSpec::Nl4d {
        luma: Some(nl4d_with_stabilize(
            2,
            Some(3.0 / 255.0),
            None,
            StabilizeSmoothing::OFF,
        )),
        chroma: Some(nl4d_with_stabilize(2, None, None, StabilizeSmoothing::OFF)),
        geometry,
    };
    assert!(
        matches!(mismatched_lookahead.validate(), Err(Error::InvalidOptions(_))),
        "mismatched pinned vs measured sigma must fail"
    );

    let dead_luma_smoothing = EngineSpec::Nl4d {
        luma: Some(nl4d_with_stabilize(2, None, None, smooth_five)),
        chroma: Some(nl4d_with_stabilize(
            2,
            None,
            Some(StabilizeStrength::HIGH),
            StabilizeSmoothing::OFF,
        )),
        geometry,
    };
    assert!(
        matches!(dead_luma_smoothing.validate(), Err(Error::InvalidOptions(_))),
        "dead smoothing on luma pass must fail"
    );

    let dead_chroma_smoothing = EngineSpec::Nl4d {
        luma: Some(nl4d_with_stabilize(
            2,
            None,
            Some(StabilizeStrength::HIGH),
            StabilizeSmoothing::OFF,
        )),
        chroma: Some(nl4d_with_stabilize(2, None, None, smooth_five)),
        geometry,
    };
    assert!(
        matches!(dead_chroma_smoothing.validate(), Err(Error::InvalidOptions(_))),
        "dead smoothing on chroma pass must fail"
    );
}

#[test]
fn asymmetric_stabilize_allocates_chroma_subpixel_ring_only_when_chroma_needs_it() {
    let client = client();
    let geometry = geometry(ChromaLayout::Yuv420);

    let luma_stab_only = EngineSpec::Nl4d {
        luma: Some(nl4d_with_stabilize(
            2,
            None,
            Some(StabilizeStrength::HIGH),
            StabilizeSmoothing::OFF,
        )),
        chroma: Some(nl4d_with_stabilize(2, None, None, StabilizeSmoothing::OFF)),
        geometry,
    };
    let ring = build_luma_motion_ring(&client, &luma_stab_only)
        .expect("build ring")
        .expect("luma motion ring");
    assert!(
        !ring.has_subpixel(),
        "luma=Some, chroma=None without grain_data must not allocate chroma subpixel ring"
    );

    let chroma_stab_only = EngineSpec::Nl4d {
        luma: Some(nl4d_with_stabilize(2, None, None, StabilizeSmoothing::OFF)),
        chroma: Some(nl4d_with_stabilize(
            2,
            None,
            Some(StabilizeStrength::HIGH),
            StabilizeSmoothing::OFF,
        )),
        geometry,
    };
    let ring = build_luma_motion_ring(&client, &chroma_stab_only)
        .expect("build ring")
        .expect("luma motion ring");
    assert!(
        ring.has_subpixel(),
        "luma=None, chroma=Some must allocate chroma subpixel ring"
    );

    let luma_stab_chroma_grain = EngineSpec::Nl4d {
        luma: Some(nl4d_with_stabilize(
            2,
            None,
            Some(StabilizeStrength::HIGH),
            StabilizeSmoothing::OFF,
        )),
        chroma: Some(Nl4dOptions {
            grain_data: true,
            ..nl4d_with_stabilize(2, None, None, StabilizeSmoothing::OFF)
        }),
        geometry,
    };
    let ring = build_luma_motion_ring(&client, &luma_stab_chroma_grain)
        .expect("build ring")
        .expect("luma motion ring");
    assert!(
        ring.has_subpixel(),
        "luma=Some, chroma=None with chroma.grain_data must allocate chroma subpixel ring"
    );
}
