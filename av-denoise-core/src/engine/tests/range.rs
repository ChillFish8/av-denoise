use crate::engine::planar::PlanarEngine;
use crate::engine::{ChromaLayout, ChromaSiting, EngineSpec, Geometry, SampleFormat};
use crate::nl4d::Nl4dOptions;
use crate::nlmeans::{NlmeansAlgorithm, NlmeansHqOptions, NlmeansOptions};
use crate::noise::scene::cells::clip_limits;
use crate::options::DenoisingMode;
use crate::testing::test_gpu_client;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const BIT_DEPTH: u8 = 10;

fn geometry(full_range: bool) -> Geometry {
    let format = SampleFormat::U16 { depth: BIT_DEPTH };

    Geometry {
        width: WIDTH,
        height: HEIGHT,
        chroma: ChromaLayout::Gray,
        input: format,
        output: format,
        chroma_siting: ChromaSiting::Unknown,
        full_range,
    }
}

fn nl4d_spec(full_range: bool) -> EngineSpec {
    EngineSpec::Nl4d {
        luma: Some(Nl4dOptions::default()),
        chroma: None,
        geometry: geometry(full_range),
    }
}

fn hq_spec(full_range: bool) -> EngineSpec {
    let nlm = NlmeansOptions {
        mode: DenoisingMode::Temporal { radius: 1 },
        ..NlmeansOptions::default()
    };
    let algorithm = NlmeansAlgorithm::Hq(NlmeansHqOptions {
        nlm,
        ..NlmeansHqOptions::default()
    });

    EngineSpec::Nlmeans {
        luma: Some(algorithm),
        chroma: None,
        geometry: geometry(full_range),
    }
}

/// The clip limits of the scene reading of an engine built from `spec`, once it takes a frame.
fn limits_after_first_push(spec: EngineSpec) -> (f32, f32) {
    let client = test_gpu_client();
    let mut engine = PlanarEngine::from_spec(&client, &spec).expect("the engine builds");

    let samples = vec![512u16; (WIDTH * HEIGHT) as usize];
    let bytes: Vec<u8> = samples.iter().flat_map(|sample| sample.to_le_bytes()).collect();
    let buffer = client.upload(&bytes).expect("upload plane");
    engine.push(&[buffer]).expect("push");

    engine
        .scene_limits_for_test()
        .expect("the luma pass reads the scene")
}

/// Checks the full range spec reads full range clip limits and the limited spec TV ones.
fn assert_range_limits(full_spec: EngineSpec, limited_spec: EngineSpec) {
    let bit_depth = u32::from(BIT_DEPTH);
    let expected_full = clip_limits(bit_depth, true);
    let expected_limited = clip_limits(bit_depth, false);
    assert_ne!(expected_full, expected_limited);

    let full = limits_after_first_push(full_spec);
    let limited = limits_after_first_push(limited_spec);

    assert_eq!(full, expected_full);
    assert_eq!(limited, expected_limited);
}

#[test]
fn a_full_range_nl4d_engine_reads_full_range_clip_limits() {
    let full_spec = nl4d_spec(true);
    let limited_spec = nl4d_spec(false);

    assert_range_limits(full_spec, limited_spec);
}

#[test]
fn a_full_range_nlmeans_hq_engine_reads_full_range_clip_limits() {
    let full_spec = hq_spec(true);
    let limited_spec = hq_spec(false);

    assert_range_limits(full_spec, limited_spec);
}
