use crate::engine::gpu_planar::GpuPlanarEngine;
use crate::engine::{ChromaLayout, ChromaSiting, EngineSpec, Geometry, SampleFormat};
use crate::gpu::{GpuBuffer, GpuClient};
use crate::nl4d::Nl4dOptions;

const WIDTH: u32 = 128;
const HEIGHT: u32 = 96;
const CHROMA_WIDTH: u32 = WIDTH / 2;
const CHROMA_HEIGHT: u32 = HEIGHT / 2;
/// Enough frames for a whole reseed window around several targets.
const FRAMES: u32 = 40;

/// The luma of every frame, in 8-bit codes.
const LUMA: f32 = 110.0;
/// The peak luma grain of the neutral half, in 8-bit codes.
const NEUTRAL_GRAIN: f32 = 4.0;
/// The peak luma grain of the coloured half, three times the neutral half's.
const COLOURED_GRAIN: f32 = 12.0;
/// The Cb and Cr of the coloured half, in 8-bit codes.
const COLOURED: (f32, f32) = (170.0, 90.0);
/// The Cb and Cr of the neutral half, in 8-bit codes.
const NEUTRAL: (f32, f32) = (128.0, 128.0);

type Planes = Vec<Vec<u8>>;

fn client() -> GpuClient {
    crate::testing::test_gpu_client()
}

fn engine(client: &GpuClient) -> GpuPlanarEngine {
    let options = Nl4dOptions::default();
    let geometry = Geometry {
        width: WIDTH,
        height: HEIGHT,
        chroma: ChromaLayout::Yuv420,
        input: SampleFormat::U8,
        output: SampleFormat::U8,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    };
    let spec = EngineSpec::Nl4d {
        luma: Some(options),
        chroma: Some(options),
        geometry,
    };

    GpuPlanarEngine::from_spec(client, &spec).expect("the engine builds")
}

/// A value between -0.5 and 0.5 from a SplitMix64 hash of `seed` and `index`.
fn grain_unit(seed: u64, index: u64) -> f32 {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ index;
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    state = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    state ^= state >> 31;

    (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
}

/// A `width` by `height` plane whose left half reads `left` and right half `right`, each with its
/// own peak grain, drawn from `seed`.
fn split_plane(width: u32, height: u32, left: (f32, f32), right: (f32, f32), seed: u64) -> Vec<u8> {
    let mut plane = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let (code, grain) = if x < width / 2 { left } else { right };
            let index = u64::from(y * width + x);
            let sample = code + 2.0 * grain * grain_unit(seed, index);
            plane.push(sample.round() as u8);
        }
    }

    plane
}

/// Frame `index` of a static clip whose luma grain is heavier where the chroma is coloured.
fn frame(index: u32) -> Planes {
    let seed = 4 * u64::from(index);
    let luma = split_plane(WIDTH, HEIGHT, (LUMA, NEUTRAL_GRAIN), (LUMA, COLOURED_GRAIN), seed);

    let (left, right) = (NEUTRAL, COLOURED);
    let cb = split_plane(
        CHROMA_WIDTH,
        CHROMA_HEIGHT,
        (left.0, 2.0),
        (right.0, 2.0),
        seed + 1,
    );
    let cr = split_plane(
        CHROMA_WIDTH,
        CHROMA_HEIGHT,
        (left.1, 2.0),
        (right.1, 2.0),
        seed + 2,
    );

    vec![luma, cb, cr]
}

const PLANE_DIMS: [(u32, u32); 3] = [
    (WIDTH, HEIGHT),
    (CHROMA_WIDTH, CHROMA_HEIGHT),
    (CHROMA_WIDTH, CHROMA_HEIGHT),
];

fn upload(client: &GpuClient, planes: &Planes) -> Vec<GpuBuffer> {
    planes
        .iter()
        .map(|plane| client.upload(plane).expect("upload plane"))
        .collect()
}

/// Writes out `ready` frames and reads them back.
fn emit(engine: &mut GpuPlanarEngine, client: &GpuClient, ready: usize) -> Vec<Planes> {
    let mut outputs = Vec::with_capacity(ready);
    for _ in 0..ready {
        let buffers: Vec<GpuBuffer> = PLANE_DIMS
            .iter()
            .map(|&(width, height)| client.alloc(u64::from(width * height)).expect("alloc output"))
            .collect();
        engine.emit_into(&buffers).expect("emit");

        let read: Planes = buffers
            .iter()
            .zip(PLANE_DIMS)
            .map(|(buffer, (width, height))| {
                let bytes: Vec<u8> = client.read(buffer).expect("the output reads back");
                bytes[..(width * height) as usize].to_vec()
            })
            .collect();
        outputs.push(read);
    }

    outputs
}

fn push(engine: &mut GpuPlanarEngine, client: &GpuClient, planes: &Planes) -> Vec<Planes> {
    let buffers = upload(client, planes);
    let ready = engine.push(&buffers).expect("push");

    emit(engine, client, ready)
}

fn push_context(engine: &mut GpuPlanarEngine, client: &GpuClient, planes: &Planes) {
    let buffers = upload(client, planes);
    engine.push_context(&buffers).expect("push_context");
}

/// Every output of the whole clip, its flushed tail included.
fn stream(engine: &mut GpuPlanarEngine, client: &GpuClient) -> Vec<Planes> {
    let mut outputs = Vec::new();
    for index in 0..FRAMES {
        let planes = frame(index);
        let emitted = push(engine, client, &planes);
        outputs.extend(emitted);
    }

    let tail = engine.finish().expect("finish");
    let flushed = emit(engine, client, tail);
    outputs.extend(flushed);

    assert_eq!(outputs.len(), FRAMES as usize, "one output per frame");
    outputs
}

/// The largest log gain in the chroma pass's tables.
fn largest_chroma_log_gain(client: &GpuClient, engine: &GpuPlanarEngine) -> f32 {
    let [_, chroma] = engine.colour_gains_for_test();
    let chroma = chroma.expect("the chroma pass fits gains");
    let gains: Vec<f32> = client.read(chroma).expect("the chroma gains read back");

    gains.iter().fold(0.0f32, |largest, gain| largest.max(gain.abs()))
}

#[test]
fn reseed_equals_streaming() {
    let client = client();
    let mut engine = engine(&client);
    let span = engine.window_span();
    let behind = span.behind as u32;
    let ahead = span.ahead as u32;

    let mut streamed = Vec::new();
    let mut largest_gain = 0.0f32;
    for index in 0..FRAMES {
        let planes = frame(index);
        let emitted = push(&mut engine, &client, &planes);
        streamed.extend(emitted);

        let gain = largest_chroma_log_gain(&client, &engine);
        largest_gain = largest_gain.max(gain);
    }

    assert!(largest_gain > 0.0, "the chroma gains stay at 1");

    for target in [behind, FRAMES / 2, FRAMES - 1 - ahead] {
        engine.reset();
        for index in target - behind..target {
            let planes = frame(index);
            push_context(&mut engine, &client, &planes);
        }

        let mut reseeded = Vec::new();
        for index in target..=target + ahead {
            let planes = frame(index);
            let emitted = push(&mut engine, &client, &planes);
            reseeded.extend(emitted);
        }

        // A continuation emits every frame from `radius` past its first through the target, so the
        // target's region is the last.
        let radius = Nl4dOptions::default().temporal_radius;
        let expected_emits = (behind - radius + 1) as usize;
        assert_eq!(reseeded.len(), expected_emits, "target {target}: emitted frames");

        let got = reseeded.last().expect("the reseed emits its target");
        let want = &streamed[target as usize];
        for (plane, name) in ["y", "u", "v"].into_iter().enumerate() {
            assert!(
                got[plane] == want[plane],
                "target {target}: {name} differs from streaming"
            );
        }
    }
}

#[test]
fn only_the_chroma_pass_fits_colour_gains() {
    let client = client();
    let mut engine = engine(&client);
    stream(&mut engine, &client);

    let [luma, chroma] = engine.colour_gains_for_test();
    assert!(luma.is_none(), "the luma pass fits colour gains");

    let chroma = chroma.expect("the chroma pass fits gains");
    let chroma_gains: Vec<f32> = client.read(chroma).expect("the chroma gains read back");
    let chroma_fitted = chroma_gains.iter().any(|&log_gain| log_gain != 0.0);
    assert!(chroma_fitted, "the chroma gains stay at 1");
}
