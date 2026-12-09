use cubecl::prelude::*;

use super::colour::{HEIGHT as COLOUR_HEIGHT, WIDTH as COLOUR_WIDTH, assert_cell_colours, hashed_means};
use super::predict::{GROUP_SETS, assert_map_matches, hashed_beta, sized_frame_readings};
use crate::collab::geometry::cell_map_len;
use crate::gpu::{GpuClient, GpuError};
use crate::noise::gpu::FrameGeometry;
use crate::noise::scene::cells::cell_fields::{CB, CR, FIELDS, LUMA};
use crate::noise::scene::cells::{cell_readings_len, run_cell_colour as cubecl_run_cell_colour};
use crate::noise::scene::fit::{ColourGroups, SceneFit};
use crate::noise::scene::gpu::{run_cell_colour, run_map_predict};
use crate::noise::scene::map::{coefficient_words, run_map_predict as cubecl_run_map_predict};
use crate::noise::tests::gpu::{
    NOISE_PARITY_SIZES,
    assert_same_bits,
    assert_sum_parity,
    cubecl_client,
    read_cubecl,
};
use crate::testing::test_gpu_client;

/// The value every reading field holds before the colour is written.
const READING_FILL: f32 = 7.0;

/// The size of the frame the predict twin reads.
const PREDICT_WIDTH: u32 = 512;
const PREDICT_HEIGHT: u32 = 384;

/// The luma, Cb and Cr of the cells the predict parity places at the start of each frame.
///
/// They cover grey cells, every luma knot and luma just inside and past the outer knots.
const EDGE_CELLS: [(f32, f32, f32); 10] = [
    (100.0, 128.0, 128.0),
    (0.0, 128.0, 128.0),
    (255.0, 128.0, 128.0),
    (0.0, 90.0, 150.0),
    (64.0, 150.0, 90.0),
    (128.0, 16.0, 240.0),
    (192.0, 240.0, 16.0),
    (255.0, 100.0, 170.0),
    (-0.5, 140.0, 128.0),
    (255.5, 128.0, 116.0),
];

/// A log level past the largest finite `f32` level.
const OVERFLOW_ETA: f32 = 100.0;

/// Every fit the predict parity runs.
///
/// These are each set of colour groups, a flat and an empty fit, then fits whose level overflows.
fn parity_fits() -> Vec<SceneFit> {
    let mut fits = Vec::with_capacity(GROUP_SETS.len() + 4);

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
        fits.push(fit);
    }

    fits.push(SceneFit::flat(9.0));
    fits.push(SceneFit::flat(0.0));
    fits.push(SceneFit::flat(f32::INFINITY));

    let luma_only = ColourGroups {
        luma: true,
        saturation: false,
        hue: false,
    };
    let overflow_beta = vec![OVERFLOW_ETA; 5];
    let overflow = SceneFit::with_groups(luma_only, overflow_beta);
    fits.push(overflow);
    fits
}

/// [sized_frame_readings] with [EDGE_CELLS] in its first cells.
fn parity_readings(width: u32, height: u32) -> Vec<f32> {
    let mut readings = sized_frame_readings(width, height, 0);
    let (cell_readings, _) = readings.as_chunks_mut::<{ FIELDS as usize }>();

    for (reading, (luma, cb, cr)) in cell_readings.iter_mut().zip(EDGE_CELLS) {
        reading[LUMA as usize] = luma;
        reading[CB as usize] = cb;
        reading[CR as usize] = cr;
    }

    readings
}

fn cubecl_cell_colour(client: &Client, means: &[f32], width: u32, height: u32) -> Vec<f32> {
    let readings_len = cell_readings_len(width, height);
    let readings = vec![READING_FILL; readings_len];
    let means_bytes = f32::as_bytes(means);
    let means_handle = client.create_from_slice(means_bytes);
    let readings_bytes = f32::as_bytes(&readings);
    let readings_handle = client.create_from_slice(readings_bytes);
    cubecl_run_cell_colour(client, &means_handle, &readings_handle, width, height);

    read_cubecl(client, readings_handle)
}

fn rust_gpu_cell_colour(client: &GpuClient, means: &[f32], frame: FrameGeometry) -> Vec<f32> {
    let readings_len = cell_readings_len(frame.width, frame.height);
    let readings = vec![READING_FILL; readings_len];
    let means_buffer = client.upload(means).expect("upload the means");
    let readings_buffer = client.upload(&readings).expect("upload the readings");

    let queued = run_cell_colour(client, &means_buffer, &readings_buffer, frame);
    queued.expect("the colour queues");

    client.read(&readings_buffer).expect("read the readings")
}

fn cubecl_map(client: &Client, readings: &[f32], fit: &SceneFit, width: u32, height: u32) -> Vec<f32> {
    let readings_bytes = f32::as_bytes(readings);
    let readings_handle = client.create_from_slice(readings_bytes);
    let words = coefficient_words(fit);
    let words_bytes = f32::as_bytes(&words);
    let coefficients = client.create_from_slice(words_bytes);
    let map_bytes = cell_map_len(width, height) * size_of::<f32>();
    let map = client.empty(map_bytes);
    cubecl_run_map_predict(client, &readings_handle, &coefficients, &map, width, height);

    read_cubecl(client, map)
}

fn rust_gpu_map(client: &GpuClient, readings: &[f32], fit: &SceneFit, frame: FrameGeometry) -> Vec<f32> {
    let readings_buffer = client.upload(readings).expect("upload the readings");
    let words = coefficient_words(fit);
    let coefficients = client.upload(&words).expect("upload the coefficients");
    let cells = cell_map_len(frame.width, frame.height);
    let map_fill = vec![f32::NAN; cells];
    let map = client.upload(&map_fill).expect("upload the map");

    let queued = run_map_predict(client, &readings_buffer, &coefficients, &map, frame);
    queued.expect("the map queues");

    client.read(&map).expect("read the map")
}

#[test]
fn cell_colour_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();

    for (width, height) in NOISE_PARITY_SIZES {
        let means = hashed_means(width, height);
        let frame = FrameGeometry { width, height };
        let expected = cubecl_cell_colour(&cubecl, &means, width, height);
        let got = rust_gpu_cell_colour(&gpu, &means, frame);

        let label = format!("{width}x{height}");
        assert_same_bits(&label, &expected, &got);
    }
}

#[test]
fn map_predict_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();
    let fits = parity_fits();

    for (width, height) in NOISE_PARITY_SIZES {
        let readings = parity_readings(width, height);
        let frame = FrameGeometry { width, height };

        for (index, fit) in fits.iter().enumerate() {
            let expected = cubecl_map(&cubecl, &readings, fit, width, height);
            let got = rust_gpu_map(&gpu, &readings, fit, frame);

            let label = format!("{width}x{height} fit {index}");
            assert_sum_parity(api, &label, &expected, &got);
        }
    }
}

#[test]
fn cell_colour_reads_the_block_means_on_rust_gpu() {
    let gpu = test_gpu_client();
    let means = hashed_means(COLOUR_WIDTH, COLOUR_HEIGHT);
    let frame = FrameGeometry {
        width: COLOUR_WIDTH,
        height: COLOUR_HEIGHT,
    };

    let got = rust_gpu_cell_colour(&gpu, &means, frame);
    assert_cell_colours(&got, &means, COLOUR_WIDTH, COLOUR_HEIGHT, READING_FILL);
}

#[test]
fn map_matches_the_fit_prediction_on_rust_gpu() {
    let gpu = test_gpu_client();
    let readings = sized_frame_readings(PREDICT_WIDTH, PREDICT_HEIGHT, 0);
    let frame = FrameGeometry {
        width: PREDICT_WIDTH,
        height: PREDICT_HEIGHT,
    };
    let fits = parity_fits();
    let (group_fits, flat_fits) = fits.split_at(GROUP_SETS.len());

    for fit in group_fits {
        let map = rust_gpu_map(&gpu, &readings, fit, frame);
        let case = format!("groups {:?}", fit.groups);
        assert_map_matches(&map, &readings, fit, &case);
    }

    let flat_map = rust_gpu_map(&gpu, &readings, &flat_fits[0], frame);
    assert!(
        flat_map.iter().all(|&value| value == 3.0),
        "a flat fit maps {flat_map:?}"
    );

    let empty_map = rust_gpu_map(&gpu, &readings, &flat_fits[1], frame);
    assert!(
        empty_map.iter().all(|&value| value == 0.0),
        "an empty fit maps a level"
    );

    for fit in &flat_fits[2..] {
        let overflow_map = rust_gpu_map(&gpu, &readings, fit, frame);
        assert!(
            overflow_map.iter().all(|&value| value == 0.0),
            "an infinite level maps {overflow_map:?}"
        );
    }
}

#[test]
fn an_empty_frame_writes_no_cell() {
    let gpu = test_gpu_client();
    let words = [READING_FILL; 16];
    let means = gpu.upload(&words).expect("upload the means");
    let readings = gpu.upload(&words).expect("upload the readings");
    let coefficients = gpu.upload(&words).expect("upload the coefficients");
    let map = gpu.upload(&words).expect("upload the map");
    let frame = FrameGeometry { width: 0, height: 64 };

    let coloured = run_cell_colour(&gpu, &means, &readings, frame);
    coloured.expect("an empty frame queues");
    let predicted = run_map_predict(&gpu, &readings, &coefficients, &map, frame);
    predicted.expect("an empty frame queues");

    let kept_readings: Vec<f32> = gpu.read(&readings).expect("read the readings");
    let kept_map: Vec<f32> = gpu.read(&map).expect("read the map");
    assert_eq!(kept_readings, words);
    assert_eq!(kept_map, words);
}

#[test]
fn short_readings_are_refused() {
    let gpu = test_gpu_client();
    let frame = FrameGeometry {
        width: COLOUR_WIDTH,
        height: COLOUR_HEIGHT,
    };
    let means_words = hashed_means(COLOUR_WIDTH, COLOUR_HEIGHT);
    let means = gpu.upload(&means_words).expect("upload the means");
    let short_words = [READING_FILL; 16];
    let short = gpu.upload(&short_words).expect("upload the readings");
    let cells = cell_map_len(COLOUR_WIDTH, COLOUR_HEIGHT);
    let map_words = vec![0.0_f32; cells];
    let map = gpu.upload(&map_words).expect("upload the map");
    let coefficients = gpu.upload(&map_words).expect("upload the coefficients");

    let colour = run_cell_colour(&gpu, &means, &short, frame);
    let predict = run_map_predict(&gpu, &short, &coefficients, &map, frame);
    assert!(
        matches!(colour, Err(GpuError::BindingRange { .. })),
        "short readings gave {colour:?} for the colour"
    );
    assert!(
        matches!(predict, Err(GpuError::BindingRange { .. })),
        "short readings gave {predict:?} for the map"
    );
}
