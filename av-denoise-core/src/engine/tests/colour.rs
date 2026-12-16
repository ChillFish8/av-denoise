use crate::engine::planar::PlanarEngine;
use crate::engine::{ChromaLayout, ChromaSiting, EngineSpec, Geometry, PlaneSource, SampleFormat};
use crate::error::Error;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::motion::pass::ring::pass_reach;
use crate::nl4d::Nl4dOptions;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const CHROMA_WIDTH: u32 = WIDTH / 2;
const CHROMA_HEIGHT: u32 = HEIGHT / 2;
/// Enough pushes for a radius 1 engine to run passes through its noise look-ahead.
const STREAM_FRAMES: u32 = 14;
/// Enough frames to hold a whole reseed window mid-clip.
const RESEED_FRAMES: u32 = 30;

type Planes = Vec<Vec<u8>>;

/// The flat colour of a test frame, in 8-bit codes.
#[derive(Debug, Clone, Copy)]
struct FrameColour {
    luma: u8,
    cb: u8,
    cr: u8,
}

const NEUTRAL: FrameColour = FrameColour {
    luma: 120,
    cb: 128,
    cr: 128,
};

const COLOURED: FrameColour = FrameColour {
    luma: 120,
    cb: 170,
    cr: 90,
};

fn client() -> GpuClient {
    crate::testing::test_gpu_client()
}

/// A radius 1 engine whose luma pass exports grain, so both passes pool colour cells.
fn engine(client: &GpuClient) -> PlanarEngine {
    let options = Nl4dOptions {
        temporal_radius: 1,
        ..Nl4dOptions::default()
    };
    let luma_options = Nl4dOptions {
        grain_data: true,
        ..options
    };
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
        luma: Some(luma_options),
        chroma: Some(options),
        geometry,
    };

    PlanarEngine::from_spec(client, &spec).expect("the engine builds")
}

/// A value between 0 and 1 from a hash of `seed` and `index`.
fn hashed_unit(seed: u32, index: u32) -> f32 {
    let mut hash = index.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2C1B_3C6D);
    hash ^= hash >> 12;

    (hash >> 8) as f32 / (1u32 << 24) as f32
}

/// A plane of `code` with about 2.3 codes of hashed noise from `seed`.
fn noisy_plane(width: u32, height: u32, code: u8, seed: u32) -> Vec<u8> {
    (0..width * height)
        .map(|index| {
            let unit = hashed_unit(seed, index);
            let sample = f32::from(code) + 8.0 * (unit - 0.5);
            sample.round() as u8
        })
        .collect()
}

/// Frame `index` of a clip of flat `colour`, with its own noise.
fn frame(colour: FrameColour, index: u32) -> Planes {
    let seed = 3 * index;
    vec![
        noisy_plane(WIDTH, HEIGHT, colour.luma, seed),
        noisy_plane(CHROMA_WIDTH, CHROMA_HEIGHT, colour.cb, seed + 1),
        noisy_plane(CHROMA_WIDTH, CHROMA_HEIGHT, colour.cr, seed + 2),
    ]
}

fn upload(client: &GpuClient, planes: &Planes) -> Vec<GpuBuffer> {
    planes
        .iter()
        .map(|plane| client.upload(plane).expect("upload plane"))
        .collect()
}

/// Writes out `ready` frames and returns their planes.
fn emit(engine: &mut PlanarEngine, client: &GpuClient, ready: usize) -> Vec<Planes> {
    let dims = [
        (WIDTH, HEIGHT),
        (CHROMA_WIDTH, CHROMA_HEIGHT),
        (CHROMA_WIDTH, CHROMA_HEIGHT),
    ];
    let mut emitted = Vec::with_capacity(ready);
    for _ in 0..ready {
        let outputs: Vec<GpuBuffer> = dims
            .iter()
            .map(|&(width, height)| {
                let pixels = u64::from(width * height);
                let bytes = SampleFormat::U8.plane_bytes(pixels);
                client.alloc(bytes).expect("alloc output plane")
            })
            .collect();
        engine.emit_into(&outputs).expect("emit");
        let planes: Planes = outputs
            .iter()
            .map(|buffer| client.read(buffer).expect("read output plane"))
            .collect();
        emitted.push(planes);
    }

    emitted
}

fn push(engine: &mut PlanarEngine, client: &GpuClient, planes: &Planes) -> Vec<Planes> {
    let buffers = upload(client, planes);
    let ready = engine.push(&buffers).expect("push");
    emit(engine, client, ready)
}

fn push_context(engine: &mut PlanarEngine, client: &GpuClient, planes: &Planes) {
    let buffers = upload(client, planes);
    engine.push_context(&buffers).expect("push_context");
}

/// Hands a frame's planes over one group at a time.
struct Source<'a> {
    client: &'a GpuClient,
    planes: &'a Planes,
}

impl PlaneSource for Source<'_> {
    fn upload(&mut self, planes: std::ops::Range<usize>) -> Result<Vec<GpuBuffer>, Error> {
        let mut uploaded = Vec::with_capacity(planes.len());
        for plane in &self.planes[planes] {
            let buffer = self.client.upload(plane)?;
            uploaded.push(buffer);
        }

        Ok(uploaded)
    }
}

fn push_from(engine: &mut PlanarEngine, client: &GpuClient, planes: &Planes) -> Vec<Planes> {
    let mut source = Source { client, planes };
    let ready = engine.push_from(&mut source).expect("push_from");
    emit(engine, client, ready)
}

#[test]
fn every_push_path_runs_scene_colour_without_legacy_cells() {
    let client = client();
    let mut engine = engine(&client);

    let first_frame = frame(NEUTRAL, 0);
    let second_frame = frame(NEUTRAL, 1);
    let third_frame = frame(NEUTRAL, 2);
    let fourth_frame = frame(NEUTRAL, 3);
    push_context(&mut engine, &client, &first_frame);
    push_context(&mut engine, &client, &second_frame);
    push(&mut engine, &client, &third_frame);
    push_from(&mut engine, &client, &fourth_frame);

    let reading_frames = 4 + pass_reach(1);
    for index in 4..reading_frames {
        let planes = frame(NEUTRAL, index);
        push(&mut engine, &client, &planes);
    }

    assert!(
        engine.colour_cells_for_test().iter().all(Option::is_none),
        "scene-driven passes do not allocate legacy colour cells"
    );
    assert!(
        engine.colour_gains_for_test().iter().all(Option::is_none),
        "scene-driven passes do not allocate legacy colour gains"
    );
}

/// Runs a neutral stream, ends it with `end`, then pushes a coloured stream and checks its outputs
/// match a fresh coloured stream bit for bit.
fn assert_new_stream_matches_fresh(end: impl FnOnce(&mut PlanarEngine, &GpuClient)) {
    let client = client();
    let mut reused = engine(&client);

    for index in 0..STREAM_FRAMES {
        let planes = frame(NEUTRAL, index);
        push(&mut reused, &client, &planes);
    }

    end(&mut reused, &client);

    let mut reused_outputs = Vec::new();
    for index in 0..STREAM_FRAMES {
        let planes = frame(COLOURED, 100 + index);
        reused_outputs.extend(push(&mut reused, &client, &planes));
    }
    let tail = reused.finish().expect("finish reused");
    reused_outputs.extend(emit(&mut reused, &client, tail));

    let mut fresh = engine(&client);
    let mut fresh_outputs = Vec::new();
    for index in 0..STREAM_FRAMES {
        let planes = frame(COLOURED, 100 + index);
        fresh_outputs.extend(push(&mut fresh, &client, &planes));
    }
    let fresh_tail = fresh.finish().expect("finish fresh");
    fresh_outputs.extend(emit(&mut fresh, &client, fresh_tail));

    assert_eq!(reused_outputs, fresh_outputs);
}

#[test]
fn an_engine_reset_leaves_the_old_stream_out_of_the_window() {
    assert_new_stream_matches_fresh(|engine, _| engine.reset());
}

#[test]
fn a_finished_stream_leaves_its_frames_out_of_the_next_window() {
    assert_new_stream_matches_fresh(|engine, client| {
        let tail = engine.finish().expect("finish");
        emit(engine, client, tail);
    });
}

/// Frame `index` of a clip whose colour drifts a little every frame.
fn drifting_frame(index: u32) -> Planes {
    let colour = FrameColour {
        luma: 100 + index as u8,
        cb: 128 + 2 * index as u8,
        cr: 128,
    };

    frame(colour, index)
}

#[test]
fn a_reseed_sees_the_streamed_window_and_outputs_bit_for_bit() {
    let client = client();
    let mut engine = engine(&client);
    let span = engine.window_span();
    let target = RESEED_FRAMES / 2;
    let first = target - span.behind as u32;
    let last = target + span.ahead as u32;

    let mut streamed = Vec::new();
    for index in 0..=last {
        streamed.extend(push(&mut engine, &client, &drifting_frame(index)));
    }

    engine.reset();
    for index in first..target {
        push_context(&mut engine, &client, &drifting_frame(index));
    }

    let mut reseeded = Vec::new();
    for index in target..=last {
        reseeded.extend(push(&mut engine, &client, &drifting_frame(index)));
    }

    let got = reseeded.last().expect("the reseed emits its target");
    let want = &streamed[target as usize];
    assert_eq!(got, want, "reseeded drifting frame must match streaming");
}
