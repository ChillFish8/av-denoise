use super::samples::{LIMITS, Noise, plain_sample};
use crate::collab::geometry::cell_map_len;
use crate::gpu::GpuClient;
use crate::noise::FrameGeometry;
use crate::noise::scene::SceneShape;
use crate::noise::scene::cells::cell_fields::{CB, CR, FIELDS, LAG1, LAG2, LEVEL, LUMA, LUMA_MAX, LUMA_MIN};
use crate::noise::scene::cells::{cell_readings_len, clip_limits};
use crate::noise::scene::fit::{CellSample, ColourGroups, MAX_SIGMA_CODES, SceneFit, fit_scene};
use crate::noise::scene::kernels::run_map_predict;
use crate::noise::scene::map::{coefficient_words, frame_sigma, median_of, predicted_deviation};
use crate::noise::scene::state::SceneReading;
use crate::testing::test_gpu_client;

/// A frame of 64 by 48 cells, enough cells for a colour fit.
const WIDTH: u32 = 512;
const HEIGHT: u32 = 384;

/// The frame both seek runs fit.
const SEEK_CENTRE: u64 = 20;

/// The newest frame both seek runs record.
const SEEK_NEWEST: u64 = 28;

/// The first frame a seek to [SEEK_CENTRE] pushes, one before its window.
const SEEK_FIRST: u64 = 11;

/// The pushes between a frame's reading and the fold of its centre.
const DELAY: u32 = 12;

/// Every set of colour groups, so each column walk of the kernel is read.
pub(super) const GROUP_SETS: [(bool, bool, bool); 8] = [
    (false, false, false),
    (true, false, false),
    (false, true, false),
    (false, false, true),
    (true, true, false),
    (true, false, true),
    (false, true, true),
    (true, true, true),
];

/// The grain variance a cell of this colour carries, in codes squared.
fn true_level(luma: f32, cb: f32, cr: f32) -> f32 {
    let brightness = luma / 255.0;
    let warmth = (cr - cb) / 224.0;

    4.0 + 6.0 * brightness * (1.0 - brightness) + 2.0 * warmth
}

/// Hashed cell readings of stream frame `frame`, with some clipped cells and some without a level.
fn frame_readings(frame: u64) -> Vec<f32> {
    sized_frame_readings(WIDTH, HEIGHT, frame)
}

/// [frame_readings] of a `width` by `height` frame.
pub(super) fn sized_frame_readings(width: u32, height: u32, frame: u64) -> Vec<f32> {
    let cells = cell_map_len(width, height);
    let mut readings = vec![0.0f32; cells * FIELDS as usize];
    let mut noise = Noise::new(0x5EED_0000 + frame);

    let (cell_readings, _) = readings.as_chunks_mut::<{ FIELDS as usize }>();
    for (cell, reading) in cell_readings.iter_mut().enumerate() {
        let luma = noise.uniform(30.0, 220.0) as f32;
        let cb = noise.uniform(70.0, 186.0) as f32;
        let cr = noise.uniform(70.0, 186.0) as f32;
        let wobble = noise.gaussian() as f32;
        let level = true_level(luma, cb, cr) * (1.0 + 0.1 * wobble);
        let clipped = cell % 37 == 0;
        let unread = cell % 53 == 0;

        reading[LEVEL as usize] = if unread { f32::NAN } else { level };
        reading[LAG1 as usize] = level;
        reading[LAG2 as usize] = level;
        reading[LUMA as usize] = luma;
        reading[LUMA_MIN as usize] = luma - 2.0;
        reading[LUMA_MAX as usize] = if clipped { 250.0 } else { luma + 2.0 };
        reading[CB as usize] = cb;
        reading[CR as usize] = cr;
    }

    readings
}

/// A design column weight for every column, small enough that `exp` stays in range.
pub(super) fn hashed_beta(columns: usize, seed: u64) -> Vec<f32> {
    let mut noise = Noise::new(seed);

    (0..columns).map(|_| noise.uniform(-0.8, 1.6) as f32).collect()
}

fn read_map(client: &GpuClient, readings: &[f32], fit: &SceneFit) -> Vec<f32> {
    let readings_buffer = client.upload(readings).expect("upload readings");
    let words = coefficient_words(fit);
    let coefficients = client.upload(&words).expect("upload coefficients");
    let cells = cell_map_len(WIDTH, HEIGHT);
    let map = client
        .alloc((cells * size_of::<f32>()) as u64)
        .expect("alloc map");
    let frame = FrameGeometry {
        width: WIDTH,
        height: HEIGHT,
    };
    run_map_predict(client, &readings_buffer, &coefficients, &map, frame).expect("run map predict");

    client.read(&map).expect("readback failed")
}

pub(super) fn assert_map_matches(map: &[f32], readings: &[f32], fit: &SceneFit, case: &str) {
    let (cell_readings, _) = readings.as_chunks::<{ FIELDS as usize }>();
    for (cell, (value, reading)) in map.iter().zip(cell_readings).enumerate() {
        let want = predicted_deviation(fit, reading);
        let tolerance = 1e-5 * want.abs().max(1.0);
        assert!(
            (value - want).abs() <= tolerance,
            "{case}: cell {cell} maps {value}, the fit predicts {want}"
        );
    }
}

#[test]
fn map_matches_the_fit_prediction() {
    let client = test_gpu_client();
    let readings = frame_readings(0);
    assert_eq!(readings.len(), cell_readings_len(WIDTH, HEIGHT));

    for (index, (luma, saturation, hue)) in GROUP_SETS.into_iter().enumerate() {
        let groups = ColourGroups {
            luma,
            saturation,
            hue,
        };
        let luma_columns = if luma { 5 } else { 1 };
        let columns = luma_columns + 2 * usize::from(saturation) + 2 * usize::from(hue);
        let beta = hashed_beta(columns, index as u64);
        let fit = SceneFit::with_groups(groups, beta);

        let map = read_map(&client, &readings, &fit);
        let case = format!("groups {groups:?}");
        assert_map_matches(&map, &readings, &fit, &case);
    }

    let flat = SceneFit::flat(9.0);
    let flat_map = read_map(&client, &readings, &flat);
    assert!(
        flat_map.iter().all(|&value| value == 3.0),
        "a flat fit maps {flat_map:?}"
    );

    let empty = SceneFit::flat(0.0);
    let empty_map = read_map(&client, &readings, &empty);
    assert!(
        empty_map.iter().all(|&value| value == 0.0),
        "an empty fit maps a level"
    );
}

fn scene_reading(client: &GpuClient) -> SceneReading {
    let shape = SceneShape {
        width: WIDTH,
        height: HEIGHT,
        reach: 2,
        delay: DELAY,
        bit_depth: 10,
        full_range: false,
    };
    let mut scene = SceneReading::new(client, shape).expect("gpu scene reading");
    scene.write_map();

    scene
}

/// Records `frames`, with the pair ending at each frame after the first read and uncut.
fn record_frames(client: &GpuClient, scene: &mut SceneReading, frames: std::ops::RangeInclusive<u64>) {
    let first = *frames.start();
    for frame in frames {
        let readings = frame_readings(frame);
        let cut = (frame > first).then_some(false);
        scene
            .record_for_test(client, frame, &readings, cut)
            .expect("record frame");
    }
}

fn read_scene_map(client: &GpuClient, scene: &SceneReading) -> Vec<f32> {
    client.read(scene.map()).expect("readback failed")
}

#[test]
fn frame_sigma_is_the_map_median() {
    let client = test_gpu_client();
    let mut scene = scene_reading(&client);
    record_frames(&client, &mut scene, 0..=SEEK_NEWEST);

    let sigma = scene
        .fit_centre(&client, SEEK_CENTRE, SEEK_NEWEST)
        .expect("the centre fits");
    let map = read_scene_map(&client, &scene);
    let readings = frame_readings(SEEK_CENTRE);
    let limits = clip_limits(10, false);

    let (cell_readings, _) = readings.as_chunks::<{ FIELDS as usize }>();
    let mut fitted: Vec<f32> = map
        .iter()
        .zip(cell_readings)
        .filter(|(_, reading)| {
            let level = reading[LEVEL as usize];
            let inside = reading[LUMA_MIN as usize] > limits.0 && reading[LUMA_MAX as usize] < limits.1;
            level.is_finite() && inside
        })
        .map(|(value, _)| *value)
        .collect();
    assert!(fitted.len() < map.len(), "no cell was left out of the median");

    fitted.sort_unstable_by(f32::total_cmp);
    let middle = fitted.len() / 2;
    let median = if fitted.len().is_multiple_of(2) {
        (fitted[middle - 1] + fitted[middle]) / 2.0
    } else {
        fitted[middle]
    };

    let want = median / 255.0;
    assert!(
        (sigma - want).abs() <= 1e-5 * want,
        "the frame sigma is {sigma}, the map median {want}"
    );
    assert!(sigma > 0.0, "the frame sigma is {sigma}");
}

#[test]
fn frame_sigma_follows_the_fit_on_the_host() {
    let readings = frame_readings(3);
    let flat = SceneFit::flat(16.0);
    let sigma = frame_sigma(&flat, &readings, LIMITS);

    assert_eq!(sigma, 4.0 / 255.0);
}

/// Feeds the same synthetic readings both ways, so it checks the window and fit alone. The real
/// stack after a seek is covered by `engine::tests::colour_gains::reseed_equals_streaming`.
#[test]
fn window_fit_is_identical_after_a_seek() {
    let client = test_gpu_client();

    let mut warm = scene_reading(&client);
    record_frames(&client, &mut warm, 0..=SEEK_NEWEST);
    let warm_sigma = warm
        .fit_centre(&client, SEEK_CENTRE, SEEK_NEWEST)
        .expect("the warm centre fits");
    let warm_map = read_scene_map(&client, &warm);

    let mut cold = scene_reading(&client);
    record_frames(&client, &mut cold, SEEK_FIRST..=SEEK_NEWEST);
    let cold_sigma = cold
        .fit_centre(&client, SEEK_CENTRE, SEEK_NEWEST)
        .expect("the cold centre fits");
    let cold_map = read_scene_map(&client, &cold);

    assert_eq!(cold_sigma, warm_sigma, "the frame sigma moved after a seek");
    assert_eq!(cold_map, warm_map, "the map moved after a seek");
}

#[test]
fn a_frame_missing_inside_the_window_is_refused() {
    let client = test_gpu_client();
    let mut scene = scene_reading(&client);
    record_frames(&client, &mut scene, 0..=24);
    record_frames(&client, &mut scene, 26..=SEEK_NEWEST);

    let refused = scene.fit_centre(&client, SEEK_CENTRE, SEEK_NEWEST);
    assert!(refused.is_err(), "a window with a missing frame was fitted");
}

#[test]
fn a_window_cut_short_by_the_newest_frame_still_fits() {
    let client = test_gpu_client();
    let mut scene = scene_reading(&client);
    record_frames(&client, &mut scene, 0..=24);

    let sigma = scene
        .fit_centre(&client, SEEK_CENTRE, 24)
        .expect("a window up to the newest frame fits");
    assert!(sigma > 0.0, "the frame sigma is {sigma}");
}

#[test]
fn a_prefetched_fit_matches_a_fit_on_the_spot() {
    let client = test_gpu_client();

    let mut streamed = scene_reading(&client);
    record_frames(&client, &mut streamed, 0..=SEEK_NEWEST + 1);
    for centre in SEEK_CENTRE - 2..SEEK_CENTRE {
        streamed
            .fit_centre(&client, centre, SEEK_NEWEST + 1)
            .expect("the centre fits");
    }

    let streamed_sigma = streamed
        .fit_centre(&client, SEEK_CENTRE, SEEK_NEWEST + 1)
        .expect("the prefetched centre fits");
    let streamed_map = read_scene_map(&client, &streamed);

    let mut spot = scene_reading(&client);
    record_frames(&client, &mut spot, 0..=SEEK_NEWEST + 1);
    let spot_sigma = spot
        .fit_centre(&client, SEEK_CENTRE, SEEK_NEWEST + 1)
        .expect("the centre fits");
    let spot_map = read_scene_map(&client, &spot);

    assert_eq!(streamed_sigma, spot_sigma);
    assert_eq!(streamed_map, spot_map);
}

#[test]
fn a_centre_fitted_again_over_its_window_fits_once_and_keeps_the_prefetch() {
    let client = test_gpu_client();
    let newest = SEEK_NEWEST + 2;
    let next_centre = SEEK_CENTRE + 1;

    let mut seeded = scene_reading(&client);
    record_frames(&client, &mut seeded, 0..=newest);
    seeded.start_trace();

    let first_sigma = seeded
        .fit_centre(&client, SEEK_CENTRE, newest - 1)
        .expect("the centre fits");
    let first_prefetch = seeded
        .prefetched_for_test()
        .expect("the next centre is prefetched");
    let again_sigma = seeded
        .fit_centre(&client, SEEK_CENTRE, newest)
        .expect("the centre fits again");
    let again_prefetch = seeded.prefetched_for_test();
    let seeded_map = read_scene_map(&client, &seeded);
    let seeded_next = seeded
        .fit_centre(&client, next_centre, newest)
        .expect("the next centre fits");

    let (prefetched_centre, prefetched_last, _) = first_prefetch;
    assert_eq!((prefetched_centre, prefetched_last), (next_centre, newest - 1));
    assert_eq!(again_prefetch, Some(first_prefetch), "the prefetch was replaced");

    let trace = seeded.take_trace();
    let centres: Vec<u64> = trace.fits.iter().map(|fit| fit.centre).collect();
    assert_eq!(centres, vec![SEEK_CENTRE, next_centre]);

    let mut spot = scene_reading(&client);
    record_frames(&client, &mut spot, 0..=newest);
    let spot_sigma = spot
        .fit_centre(&client, SEEK_CENTRE, newest)
        .expect("the centre fits");
    let spot_map = read_scene_map(&client, &spot);
    let spot_next = spot
        .fit_centre(&client, next_centre, newest)
        .expect("the next centre fits");

    assert_eq!(first_sigma, spot_sigma);
    assert_eq!(again_sigma, spot_sigma);
    assert_eq!(seeded_map, spot_map);
    assert_eq!(seeded_next, spot_next);
}

fn sorted_median_reference(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }

    values.sort_unstable_by(f32::total_cmp);

    let count = values.len();
    let upper = values[count / 2];
    let lower = values[(count - 1) / 2];

    (lower + upper) * 0.5
}

#[test]
fn median_of_matches_sorted_median_bit_for_bit() {
    let cases: [Vec<f32>; 6] = [
        vec![],
        vec![4.25],
        vec![9.0, 1.0],
        vec![5.0, 2.0, 8.0],
        vec![3.0, 3.0, 3.0, 3.0],
        vec![-0.0, 0.0, 1.0e-38, 1.0e30, 2.5, 2.5],
    ];

    for case in cases {
        let mut fast = case.clone();
        let mut reference = case;
        let got = median_of(&mut fast);
        let want = sorted_median_reference(&mut reference);
        assert_eq!(got.to_bits(), want.to_bits());
    }

    let mut noise = Noise::new(0xBEEF_1234);
    for count in [32_399usize, 32_400usize] {
        let values: Vec<f32> = (0..count).map(|_| noise.uniform(0.0, 50.0) as f32).collect();
        let mut fast = values.clone();
        let mut reference = values;
        let got = median_of(&mut fast);
        let want = sorted_median_reference(&mut reference);
        assert_eq!(got.to_bits(), want.to_bits(), "count={count}");
    }
}

#[test]
fn gpu_map_respects_scene_fit_max_level_cap_including_overflow() {
    let client = test_gpu_client();
    let readings = frame_readings(7);

    // Fitted scene with a sparse bright/saturated outlier pocket.
    let mut noise = Noise::new(41);
    let mut samples: Vec<CellSample> = (0..12_000)
        .map(|_| {
            let luma = noise.uniform(30.0, 140.0);
            let mut sample = plain_sample(4.0, luma);
            let cb = noise.uniform(116.0, 140.0) as f32;
            let cr = noise.uniform(116.0, 140.0) as f32;
            sample.set_chroma(cb, cr);
            sample
        })
        .collect();
    for _ in 0..300 {
        let luma = noise.uniform(210.0, 232.0);
        let mut outlier = plain_sample(5_000.0, luma);
        outlier.set_chroma(224.0, 128.0);
        samples.push(outlier);
    }

    let fitted = fit_scene(&samples, LIMITS);
    let cap = fitted.max_level.expect("fitted scene has max_level");
    let fitted_map = read_map(&client, &readings, &fitted);
    assert_map_matches(&fitted_map, &readings, &fitted, "fitted outlier cap");

    let max_sigma = cap.sqrt();
    assert!(max_sigma <= MAX_SIGMA_CODES);
    assert!(
        fitted_map.iter().all(|&value| value <= max_sigma + 1.0e-4),
        "fitted GPU map exceeded cap sigma {max_sigma}"
    );

    // Overflowing eta (+inf from exp(100)) with max_level set clamps to sqrt(max_level) on GPU and CPU.
    let luma_only = ColourGroups {
        luma: true,
        saturation: false,
        hue: false,
    };
    let mut capped_overflow = SceneFit::with_groups(luma_only, vec![100.0; 5]);
    capped_overflow.max_level = Some(36.0);
    let overflow_map = read_map(&client, &readings, &capped_overflow);
    assert_map_matches(&overflow_map, &readings, &capped_overflow, "capped overflow");
    assert!(
        overflow_map.iter().all(|&value| (value - 6.0).abs() <= 1.0e-5),
        "capped overflow map did not clamp to 6.0"
    );
}
