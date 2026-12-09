use cubecl::prelude::*;

use super::cells::{
    check_a_fully_held_stack_reads_nan,
    check_cells_match_host_reference,
    check_faint_grain_on_a_bright_plate_matches_host_reference,
    check_fractional_pan_keeps_the_level,
    check_held_frames_on_twos_read_the_true_level,
    check_level_reads_injected_white_grain,
    hashed_chroma,
    hashed_stack_sized,
};
use super::colour::{HEIGHT as COLOUR_HEIGHT, WIDTH as COLOUR_WIDTH, assert_cell_colours, hashed_means};
use super::predict::{GROUP_SETS, assert_map_matches, hashed_beta, sized_frame_readings};
use super::reference::HostStack;
use super::runner::{
    Readings,
    RingPlacement,
    gpu_cell_readings_at,
    rust_gpu_cell_readings,
    rust_gpu_cell_readings_at,
};
use crate::collab::geometry::cell_map_len;
use crate::engine::ChromaLayout;
use crate::gpu::parity::is_bit_exact;
use crate::gpu::{GpuApi, GpuBuffer, GpuClient, GpuError};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::RingLayout;
use crate::noise::gpu::FrameGeometry;
use crate::noise::scene::cells::cell_fields::{CB, CR, FIELDS, LUMA};
use crate::noise::scene::cells::{cell_readings_len, run_cell_colour as cubecl_run_cell_colour};
use crate::noise::scene::fit::{ColourGroups, SceneFit};
use crate::noise::scene::gpu::{
    GpuCellStack,
    GpuPassRing,
    GpuStackMember,
    run_cell_colour,
    run_map_predict,
    run_scene_cells,
};
use crate::noise::scene::map::{coefficient_words, run_map_predict as cubecl_run_map_predict};
use crate::noise::tests::gpu::{
    NOISE_PARITY_SIZES,
    assert_same_bits,
    assert_sum_parity,
    cubecl_client,
    device_align,
    read_cubecl,
};
use crate::testing::test_gpu_client;

/// The value every reading field holds before the colour is written.
const READING_FILL: f32 = 7.0;

/// A frame smaller than one cell on both axes, with no power-of-two side.
const PART_CELL_SIZE: (u32, u32) = (7, 6);

/// The ring the cell parity reads, two centre slots with the stack's centre in the last.
///
/// Every parity stack reaches at most 4 frames, so the ring holds 4 slices per slot. Lag -1 lands in
/// slice 3 of slot 1, the ring's last, so its field and stats end where the buffers end.
const PARITY_PLACEMENT: RingPlacement = RingPlacement {
    depth: 2,
    centre_slot: 1,
};

/// The side of the frames the refusal test binds.
const REFUSAL_SIDE: u32 = 64;

/// The ring reach the refusal test binds, 4 slices of a 5 slice period.
const REFUSAL_REACH: u32 = 2;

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

/// One stack the cell parity reads.
struct ParityCase {
    /// What the stack covers, for failure messages.
    label: &'static str,
    /// The frames and fields read.
    stack: HostStack,
}

impl ParityCase {
    fn new(label: &'static str, stack: HostStack) -> Self {
        Self { label, stack }
    }
}

/// The stacks the cell parity reads on a `width` by `height` frame, labelled.
///
/// They run from 0 to 4 live members. They cover a lone cut member, a cut member beside live ones,
/// a held member that repeats the centre, members that all sit after the centre, and 4:2:2 and
/// 4:2:0 chroma.
fn parity_stacks(width: u32, height: u32) -> Vec<ParityCase> {
    let sized = |lags: &[i32], seed: u32| hashed_stack_sized(width, height, lags, seed);

    let empty = sized(&[], 10);

    let mut lone_cut = sized(&[-1], 20);
    lone_cut.members[0].cut = true;

    let lone = sized(&[-1], 30);

    let mut two_live = sized(&[-2, -1, 1], 40);
    two_live.members[0].cut = true;
    let chroma_422 = hashed_chroma(width, height, ChromaLayout::Yuv422, 41);
    two_live.chroma = Some((chroma_422, ChromaLayout::Yuv422));

    let three_live = sized(&[1, 2, 3], 50);

    let mut held = sized(&[-2, -1, 1, 2], 60);
    held.members[1].plane = held.centre.clone();
    held.members[1].vectors.fill([0, 0]);
    held.members[1].offsets.fill([0.0, 0.0]);
    let chroma_420 = hashed_chroma(width, height, ChromaLayout::Yuv420, 61);
    held.chroma = Some((chroma_420, ChromaLayout::Yuv420));

    let stream_start = sized(&[1, 2, 3, 4], 70);

    vec![
        ParityCase::new("no members", empty),
        ParityCase::new("lone cut member", lone_cut),
        ParityCase::new("lone member", lone),
        ParityCase::new("two live of three", two_live),
        ParityCase::new("three after the centre", three_live),
        ParityCase::new("held member", held),
        ParityCase::new("stream start", stream_start),
    ]
}

/// One field of every reading.
fn field_values(readings: &Readings, field: usize) -> Vec<f32> {
    readings.iter().map(|reading| reading[field]).collect()
}

/// Compares readings field by field, bit for bit on Vulkan.
///
/// On Metal a field keeps its NaN marks exactly, and its other values stay within the sum tolerance
/// of the field's own largest value.
fn assert_readings_parity(api: GpuApi, label: &str, expected: &Readings, got: &Readings) {
    assert_eq!(expected.len(), got.len(), "{label}: the cell counts differ");

    for field in 0..FIELDS as usize {
        let expected_field = field_values(expected, field);
        let got_field = field_values(got, field);
        let field_label = format!("{label} field {field}");
        if is_bit_exact(api) {
            assert_same_bits(&field_label, &expected_field, &got_field);
            continue;
        }

        let expected_marks: Vec<bool> = expected_field.iter().map(|value| value.is_nan()).collect();
        let got_marks: Vec<bool> = got_field.iter().map(|value| value.is_nan()).collect();
        assert_eq!(expected_marks, got_marks, "{field_label}: the NaN marks differ");

        let expected_values: Vec<f32> = expected_field
            .into_iter()
            .filter(|value| !value.is_nan())
            .collect();
        let got_values: Vec<f32> = got_field.into_iter().filter(|value| !value.is_nan()).collect();
        assert_sum_parity(api, &field_label, &expected_values, &got_values);
    }
}

#[test]
fn cell_readings_match_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();
    let sizes = NOISE_PARITY_SIZES.into_iter().chain([PART_CELL_SIZE]);

    for (width, height) in sizes {
        for case in parity_stacks(width, height) {
            let expected = gpu_cell_readings_at(&cubecl, &case.stack, PARITY_PLACEMENT);
            let got = rust_gpu_cell_readings_at(&gpu, &case.stack, PARITY_PLACEMENT);

            let label = format!("{width}x{height} {}", case.label);
            assert_readings_parity(api, &label, &expected, &got);
        }
    }
}

#[test]
fn level_reads_injected_white_grain_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_level_reads_injected_white_grain(|stack| rust_gpu_cell_readings(&gpu, stack));
}

#[test]
fn fractional_pan_keeps_the_level_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_fractional_pan_keeps_the_level(|stack| rust_gpu_cell_readings(&gpu, stack));
}

#[test]
fn held_frames_on_twos_read_the_true_level_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_held_frames_on_twos_read_the_true_level(|stack| rust_gpu_cell_readings(&gpu, stack));
}

#[test]
fn a_fully_held_stack_reads_nan_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_a_fully_held_stack_reads_nan(|stack| rust_gpu_cell_readings(&gpu, stack));
}

#[test]
fn cells_match_host_reference_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_cells_match_host_reference(|stack| rust_gpu_cell_readings(&gpu, stack));
}

#[test]
fn faint_grain_on_a_bright_plate_matches_host_reference_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_faint_grain_on_a_bright_plate_matches_host_reference(|stack| rust_gpu_cell_readings(&gpu, stack));
}

/// A zeroed pass ring, a flat plane and a readings buffer for the launch checks.
struct LaunchRig {
    /// Where each lag sits in the ring.
    layout: RingLayout,
    /// The ring's whole-pixel vectors.
    vectors: GpuBuffer,
    /// The ring's sub-pixel offsets.
    offsets: GpuBuffer,
    /// The ring's pair stats.
    stats: GpuBuffer,
    /// A [REFUSAL_SIDE] square plane of mid grey.
    plane: GpuBuffer,
    /// Readings of the [REFUSAL_SIDE] square frame, every value [READING_FILL].
    out: GpuBuffer,
}

impl LaunchRig {
    fn new(gpu: &GpuClient) -> Self {
        let grid = PassGrid::for_level(REFUSAL_SIDE, REFUSAL_SIDE, &FINE);
        let align = device_align(gpu);
        let layout = RingLayout::new(&grid, REFUSAL_REACH, 1, align);
        let vector_bytes = layout.vector_bytes();
        let stats_bytes = layout.stats_bytes();
        let vectors = gpu.alloc(vector_bytes).expect("allocate the vectors");
        let offsets = gpu.alloc(vector_bytes).expect("allocate the offsets");
        let stats = gpu.alloc(stats_bytes).expect("allocate the stats");

        let pixels = (REFUSAL_SIDE * REFUSAL_SIDE) as usize;
        let samples = vec![0.5_f32; pixels];
        let plane = gpu.upload(&samples).expect("upload the plane");
        let out_len = cell_readings_len(REFUSAL_SIDE, REFUSAL_SIDE);
        let out_fill = vec![READING_FILL; out_len];
        let out = gpu.upload(&out_fill).expect("upload the readings");

        Self {
            layout,
            vectors,
            offsets,
            stats,
            plane,
            out,
        }
    }

    fn ring(&self) -> GpuPassRing<'_> {
        GpuPassRing {
            vectors: &self.vectors,
            offsets: &self.offsets,
            stats: &self.stats,
            layout: &self.layout,
        }
    }

    /// Reads a stack of `lags` around the rig's plane on a `frame` sized frame.
    fn run(&self, gpu: &GpuClient, lags: &[i32], frame: FrameGeometry) -> Result<(), GpuError> {
        let members: Vec<GpuStackMember> = lags
            .iter()
            .map(|lag| GpuStackMember {
                lag: *lag,
                plane: &self.plane,
            })
            .collect();
        let stack = GpuCellStack {
            frame,
            centre: &self.plane,
            members: &members,
            chroma: None,
        };
        let ring = self.ring();

        run_scene_cells(gpu, &ring, 0, &stack, &self.out)
    }
}

#[test]
fn lags_the_ring_cannot_hold_are_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let rig = LaunchRig::new(&gpu);
    let frame = FrameGeometry {
        width: REFUSAL_SIDE,
        height: REFUSAL_SIDE,
    };

    // Lag 5 is past the span of 4, lags -2 and 3 share a slice of the 5 slice period, and lag 0 is
    // the centre.
    let cases: [&[i32]; 3] = [&[5], &[-2, 3], &[0]];
    for lags in cases {
        let result = rig.run(&gpu, lags, frame);
        assert!(
            matches!(result, Err(GpuError::StackLag { .. })),
            "lags {lags:?} gave {result:?}"
        );
    }

    let crowded = rig.run(&gpu, &[-2, -1, 1, 2, 3], frame);
    assert!(
        matches!(crowded, Err(GpuError::LaunchMismatch { .. })),
        "five members gave {crowded:?}"
    );
}

#[test]
fn an_empty_frame_reads_no_cell_on_rust_gpu() {
    let gpu = test_gpu_client();
    let rig = LaunchRig::new(&gpu);
    let frame = FrameGeometry {
        width: 0,
        height: REFUSAL_SIDE,
    };

    let queued = rig.run(&gpu, &[-1, 1], frame);
    queued.expect("an empty frame queues");

    let kept: Vec<f32> = gpu.read(&rig.out).expect("read the readings");
    assert!(
        kept.iter().all(|&value| value == READING_FILL),
        "an empty frame wrote a cell"
    );
}
