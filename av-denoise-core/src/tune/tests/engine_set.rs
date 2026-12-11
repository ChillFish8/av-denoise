use crate::engine::{ChromaLayout, ChromaSiting, DevicePlane, EngineSpec, Geometry, SampleFormat};
use crate::gpu::GpuClient;
use crate::nlmeans::gpu::zero::zero_words;
use crate::nlmeans::{DenoisingMode, NlmeansAlgorithm, NlmeansOptions};
use crate::tune::engine_set::EngineSet;
use crate::tune::setup::KernelSetup;
use crate::tune::{TuningConfig, TuningFrame, TuningMode};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const PLANE_BYTES: usize = (WIDTH * HEIGHT) as usize;

fn gray_geometry(width: u32, height: u32) -> Geometry {
    Geometry {
        width,
        height,
        chroma: ChromaLayout::Gray,
        input: SampleFormat::U8,
        output: SampleFormat::U8,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

fn spec(mode: DenoisingMode) -> EngineSpec {
    let options = NlmeansOptions {
        mode,
        ..NlmeansOptions::default()
    };

    EngineSpec::Nlmeans {
        luma: Some(NlmeansAlgorithm::Fast(options)),
        chroma: None,
        geometry: gray_geometry(WIDTH, HEIGHT),
    }
}

fn spatial() -> EngineSpec {
    spec(DenoisingMode::Spacial)
}

fn temporal() -> EngineSpec {
    spec(DenoisingMode::Temporal { radius: 1 })
}

fn off() -> TuningConfig {
    TuningConfig {
        mode: TuningMode::Off,
        ..TuningConfig::default()
    }
}

fn build_set(specs: &[EngineSpec]) -> (EngineSet, GpuClient) {
    let client = crate::testing::test_gpu_client();
    let setup = KernelSetup::default();
    let set = EngineSet::build(&client, specs, &off(), &setup).expect("the set builds");

    (set, client)
}

fn flat_frame(client: &GpuClient, engines: usize) -> TuningFrame {
    let bytes = vec![100u8; PLANE_BYTES];
    let planes = (0..engines)
        .map(|_| vec![client.upload(&bytes).expect("upload plane")])
        .collect();

    TuningFrame::new(planes)
}

#[test]
fn a_spatial_set_times_every_frame() {
    let (mut set, client) = build_set(&[spatial()]);
    let frame = flat_frame(&client, 1);

    for _ in 0..3 {
        let timed = set.timed_frame(&frame).expect("the frame runs");

        assert!(timed.is_some());
    }
}

#[test]
fn a_temporal_set_times_nothing_until_its_window_fills() {
    let (mut set, client) = build_set(&[temporal()]);
    let frame = flat_frame(&client, 1);

    let first = set.timed_frame(&frame).expect("the first frame runs");
    let second = set.timed_frame(&frame).expect("the second frame runs");

    assert!(first.is_none());
    assert!(second.is_some());
}

#[test]
fn copied_frames_are_independent_of_their_source() {
    let client = crate::testing::test_gpu_client();
    let specs = [spatial()];
    let bytes = vec![7u8; PLANE_BYTES];
    let source = client.upload(&bytes).expect("upload source");
    let plane = DevicePlane::new(&source, WIDTH, HEIGHT);
    let planes = [plane];

    let frame = TuningFrame::copy_from(&client, &specs, &[&planes]).expect("the frame copies");

    let range = source.range(0, PLANE_BYTES as u64);
    zero_words(&client, range).expect("zero source");

    let copied = frame.planes_for(0, &specs[0]);
    let read = client.read::<u8>(copied[0].buffer()).expect("the copy reads");

    assert_eq!(read, bytes);
}

#[test]
fn engines_out_of_step_are_an_error() {
    let (mut set, client) = build_set(&[spatial(), temporal()]);
    let frame = flat_frame(&client, 2);

    let result = set.timed_frame(&frame);

    assert!(result.is_err());
}

#[test]
fn copying_the_wrong_number_of_planes_is_an_error() {
    let client = crate::testing::test_gpu_client();
    let specs = [spatial()];
    let none: [&[DevicePlane<'_>]; 0] = [];
    let empty: [DevicePlane<'_>; 0] = [];

    let outer = TuningFrame::copy_from(&client, &specs, &none);
    let inner = TuningFrame::copy_from(&client, &specs, &[&empty]);

    assert!(matches!(outer, Err(crate::Error::PlaneMismatch(_))));
    assert!(matches!(inner, Err(crate::Error::PlaneMismatch(_))));
}

#[test]
fn an_empty_set_is_an_error() {
    let client = crate::testing::test_gpu_client();
    let setup = KernelSetup::default();

    let result = EngineSet::build(&client, &[], &off(), &setup);

    assert!(matches!(result, Err(crate::Error::InvalidOptions(_))));
}

#[test]
fn copies_of_an_odd_sized_plane_match_their_source_byte_for_byte() {
    let client = crate::testing::test_gpu_client();
    let specs = [EngineSpec::Nlmeans {
        luma: Some(NlmeansAlgorithm::Fast(NlmeansOptions::default())),
        chroma: None,
        geometry: gray_geometry(61, 37),
    }];
    let geometry = specs[0].geometry();
    let bytes = geometry.plane_bytes(0, SampleFormat::U8);
    let pattern: Vec<u8> = (0..bytes).map(|index| (index * 7 + index / 251) as u8).collect();
    let source = client.upload(&pattern).expect("upload pattern");
    let planes = [DevicePlane::new(&source, 61, 37)];

    let frame = TuningFrame::copy_from(&client, &specs, &[&planes]).expect("the frame copies");

    let copied = frame.planes_for(0, &specs[0]);
    let read = client.read::<u8>(copied[0].buffer()).expect("the copy reads");

    assert_eq!(read, pattern);
}

#[test]
fn copies_of_a_yuv_frame_keep_each_planes_size() {
    let client = crate::testing::test_gpu_client();
    let geometry = Geometry {
        chroma: ChromaLayout::Yuv420,
        ..gray_geometry(61, 37)
    };
    let specs = [EngineSpec::Nlmeans {
        luma: Some(NlmeansAlgorithm::Fast(NlmeansOptions::default())),
        chroma: None,
        geometry,
    }];
    let patterns: Vec<Vec<u8>> = (0..3)
        .map(|plane| {
            let bytes = geometry.plane_bytes(plane, SampleFormat::U8);
            (0..bytes).map(|index| (index * 3 + plane) as u8).collect()
        })
        .collect();
    let sources: Vec<_> = patterns
        .iter()
        .map(|pattern| client.upload(pattern).expect("upload plane"))
        .collect();
    let planes = [
        DevicePlane::new(&sources[0], 61, 37),
        DevicePlane::new(&sources[1], 31, 19),
        DevicePlane::new(&sources[2], 31, 19),
    ];

    let frame = TuningFrame::copy_from(&client, &specs, &[&planes]).expect("the frame copies");

    let copied = frame.planes_for(0, &specs[0]);
    let sizes: Vec<(u32, u32)> = copied
        .iter()
        .map(|plane| (plane.width(), plane.height()))
        .collect();
    assert_eq!(sizes, [(61, 37), (31, 19), (31, 19)]);

    for (plane, pattern) in copied.iter().zip(&patterns) {
        let read = client.read::<u8>(plane.buffer()).expect("the copy reads");
        assert_eq!(&read, pattern);
    }
}
