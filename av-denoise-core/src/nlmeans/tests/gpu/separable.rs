use super::{gpu_sums, read_gpu_sums};
use crate::gpu::parity::{FieldBound, assert_sum_parity, is_bit_exact};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::nlmeans::gpu::separable::{
    run_horizontal_sum,
    run_horizontal_sum_pair,
    run_vertical_weight,
    run_vweight_pair_accumulate,
};
use crate::nlmeans::gpu::{AccumBuffers, ConfidenceViews, NlmGeometry};
use crate::nlmeans::tests::reference::pixel::host_distance_pair;
use crate::nlmeans::tests::reference::separable::{
    BoxShape,
    ConfidenceGrid,
    PairLaunch,
    host_horizontal_sum,
    host_vertical_sum,
    host_vertical_weight,
    host_vweight_pair_accumulate,
};
use crate::nlmeans::tests::reference::{HostAccum, NLM_PARITY_SIZES, host_welsch_weight, noisy_ring};
use crate::noise::tests::nlm_noise_words;
use crate::noise::{DERIVED_H2_INV_NORM, spatial_offset_index, spatial_offset_lut_len};
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::hashed_unit;

const WIDTH: u32 = 40;
const HEIGHT: u32 = 20;
const SEARCH_RADIUS: u32 = 3;
const PATCH_RADII: [u32; 2] = [9, 16];
const H2_INV_NORM: f32 = 0.6;
const NOISE_OFFSET: f32 = 1.13;
const MAX_RELATIVE: f32 = 1.0e-5;

/// The patch radii the host reference cases run, one per bucket.
const REFERENCE_PATCH_RADII: [u32; 2] = [9, 16];

/// The slots of each parity ring.
const RING_FRAMES: u32 = 3;

/// The slot the distances are measured from.
const FRAME_T: u32 = 1;

/// The forward neighbour's slot.
const FRAME_FWD: u32 = 2;

/// The backward neighbour's slot.
const FRAME_BWD: u32 = 0;

/// The search offset of every parity case.
const PARITY_OFFSET: (i32, i32) = (3, -2);

/// The strength of the parity cases, which keeps the weights well clear of 0 and 1.
const PARITY_H2_INV_NORM: f32 = 0.1;

/// The spatial table of the vertical weight cases, one entry per search offset at radius 2.
const TABLE_LEN: u32 = 25;

/// The table entry the vertical weight cases read.
const TABLE_INDEX: u32 = 7;

/// The pixels between neighbouring confidence blocks.
const CONFIDENCE_STEP: u32 = 16;

/// A strength so large that a sum past the offset gives a weight of exactly 0.
///
/// A sum at or below the offset still gives exactly 1, so each weight shows which side of the
/// offset its sum fell.
const GATE_STRENGTH: f32 = f32::MAX;

/// The most pixels whose sums [vertical_sum_matches_host_reference] probes per frame.
const PROBED_PIXELS: usize = 32;

/// The largest relative gap a vertical weight may show against the host weight.
///
/// The host `exp` and the GPU's differ by a few ULPs. The largest gap seen is 3.1e-6, and the
/// bound is the next power of two past 4 times that.
const HOST_WEIGHT_RELATIVE: f32 = 1.0 / 65536.0;

/// The relative bounds of each accumulator lane against the host reference.
///
/// The largest gaps seen are 2.1e-7 and 1.2e-7. Each bound is the next power of two past 4 times
/// its gap.
const ACCUM_LANE_BOUNDS: [FieldBound; 2] = [
    FieldBound::relative(1.0 / 1_048_576.0),
    FieldBound::relative(1.0 / 2_097_152.0),
];

/// The relative bound of the weight sums against the host reference.
///
/// The largest gap seen is 1.2e-7, and the bound is the next power of two past 4 times that.
const WEIGHT_SUM_BOUND: FieldBound = FieldBound::relative(1.0 / 1_048_576.0);

/// The relative bound of the largest weights against the host reference.
///
/// The largest gap seen is 3.0e-6, and the bound is the next power of two past 4 times that.
const MAX_WEIGHT_BOUND: FieldBound = FieldBound::relative(1.0 / 65536.0);

/// The value every rust-gpu output starts at, so a pixel the kernel skips shows.
const UNWRITTEN: f32 = -7.0;

/// The row sums of a paired horizontal launch.
struct RowSumPair {
    /// The forward distances' row sums.
    forward: Vec<f32>,
    /// The backward distances' row sums.
    backward: Vec<f32>,
}

/// Both confidence grids in one buffer, the backward one at the device's storage alignment.
struct UploadedConfidence {
    /// The buffer holding both grids.
    buffer: GpuBuffer,
    /// The byte the backward grid starts at.
    backward_offset: u64,
}

fn plane_geometry(width: u32, height: u32) -> NlmGeometry {
    NlmGeometry {
        width,
        height,
        channels: 1,
    }
}

fn hashed_values(len: usize, seed: u32) -> Vec<f32> {
    (0..len as u32).map(|index| hashed_unit(index, seed)).collect()
}

fn spatial_table() -> Vec<f32> {
    (0..TABLE_LEN).map(|index| 0.9 + 0.05 * index as f32).collect()
}

fn unwritten(len: usize) -> Vec<f32> {
    vec![UNWRITTEN; len]
}

fn confidence_grid(width: u32, height: u32) -> ConfidenceGrid {
    let blocks_x = (width / CONFIDENCE_STEP).max(1);
    let blocks_y = (height / CONFIDENCE_STEP).max(1);
    let blocks = (blocks_x * blocks_y) as usize;
    let forward = hashed_values(blocks, 11);
    let backward = hashed_values(blocks, 12);

    ConfidenceGrid {
        forward,
        backward,
        step: CONFIDENCE_STEP,
        blocks_x,
        blocks_y,
    }
}

fn accum_start(geometry: NlmGeometry, seed: u32) -> HostAccum {
    let pixels = geometry.pixels() as usize;
    let words = geometry.frame_words() as usize;

    HostAccum {
        accum: hashed_values(words, seed),
        weight_sum: hashed_values(pixels, seed + 1),
        max_weight: hashed_values(pixels, seed + 2),
    }
}

fn rust_gpu_horizontal_sum(gpu: &GpuClient, shape: BoxShape, plane: &[f32]) -> Result<Vec<f32>, GpuError> {
    let geometry = plane_geometry(shape.width, shape.height);
    let start = unwritten(plane.len());
    let input = gpu.upload(plane)?;
    let output = gpu.upload(&start)?;

    run_horizontal_sum(gpu, geometry, shape.patch_radius, &input, &output)?;

    gpu.read(&output)
}

fn rust_gpu_vertical_weight(
    gpu: &GpuClient,
    shape: BoxShape,
    row_sums: &[f32],
    noise_words: &[f32],
    table: &[f32],
    offset_index: u32,
) -> Result<Vec<f32>, GpuError> {
    let geometry = plane_geometry(shape.width, shape.height);
    let start = unwritten(row_sums.len());
    let input = gpu.upload(row_sums)?;
    let output = gpu.upload(&start)?;
    let noise = gpu.upload(noise_words)?;
    let offsets = gpu.upload(table)?;

    run_vertical_weight(
        gpu,
        geometry,
        shape.patch_radius,
        &input,
        &output,
        &noise,
        &offsets,
        offset_index,
    )?;

    gpu.read(&output)
}

fn rust_gpu_horizontal_sum_pair(
    gpu: &GpuClient,
    shape: BoxShape,
    plane_fwd: &[f32],
    plane_bwd: &[f32],
) -> Result<RowSumPair, GpuError> {
    let geometry = plane_geometry(shape.width, shape.height);
    let start = unwritten(plane_fwd.len());
    let input_fwd = gpu.upload(plane_fwd)?;
    let input_bwd = gpu.upload(plane_bwd)?;
    let output_fwd = gpu.upload(&start)?;
    let output_bwd = gpu.upload(&start)?;

    run_horizontal_sum_pair(
        gpu,
        geometry,
        shape.patch_radius,
        &input_fwd,
        &input_bwd,
        &output_fwd,
        &output_bwd,
    )?;

    let forward = gpu.read(&output_fwd)?;
    let backward = gpu.read(&output_bwd)?;
    Ok(RowSumPair { forward, backward })
}

fn upload_confidence(gpu: &GpuClient, grid: &ConfidenceGrid) -> Result<UploadedConfidence, GpuError> {
    let alignment = gpu.properties().storage_offset_alignment;
    let grid_bytes = grid.forward.len() as u64 * WORD_BYTES;
    let backward_offset = grid_bytes.next_multiple_of(alignment);
    let backward_start = (backward_offset / WORD_BYTES) as usize;

    let mut words = vec![0.0; backward_start];
    words[..grid.forward.len()].copy_from_slice(&grid.forward);
    words.extend_from_slice(&grid.backward);

    let buffer = gpu.upload(&words)?;
    Ok(UploadedConfidence {
        buffer,
        backward_offset,
    })
}

fn confidence_views<'a>(grid: &ConfidenceGrid, uploaded: &'a UploadedConfidence) -> ConfidenceViews<'a> {
    let grid_bytes = grid.forward.len() as u64 * WORD_BYTES;
    let forward = uploaded.buffer.range(0, grid_bytes);
    let backward = uploaded.buffer.range(uploaded.backward_offset, grid_bytes);

    ConfidenceViews {
        forward,
        backward,
        step: grid.step,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
    }
}

fn rust_gpu_vweight_pair(gpu: &GpuClient, launch: &PairLaunch) -> Result<HostAccum, GpuError> {
    let hsum_fwd = gpu.upload(launch.hsum_fwd)?;
    let hsum_bwd = gpu.upload(launch.hsum_bwd)?;
    let input = gpu.upload(launch.ring)?;
    let noise = gpu.upload(launch.noise)?;
    let accum = gpu_sums(gpu, launch.start)?;

    let mut uploaded = None;
    if let Some(grid) = launch.confidence {
        let grids = upload_confidence(gpu, grid)?;
        uploaded = Some(grids);
    }

    let mut confidence = None;
    if let (Some(grid), Some(grids)) = (launch.confidence, &uploaded) {
        let views = confidence_views(grid, grids);
        confidence = Some(views);
    }

    run_vweight_pair_accumulate(
        gpu,
        launch.geometry,
        launch.patch_radius,
        &hsum_fwd,
        &hsum_bwd,
        &input,
        &accum,
        confidence,
        &noise,
        launch.frames,
        launch.offset,
    )?;

    read_gpu_sums(gpu, &accum)
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    let gap = (actual - expected).abs() / expected.abs();
    assert!(gap <= MAX_RELATIVE, "{what}: {actual} against {expected}");
}

fn hashed_plane(seed: u32) -> Vec<f32> {
    (0..WIDTH * HEIGHT)
        .map(|index| hashed_unit(index, seed))
        .collect()
}

#[test]
fn the_vertical_weight_reads_the_strength_word_and_its_table_entry_on_rust_gpu() {
    let gpu = test_gpu_client();
    let row_sums = hashed_plane(1);
    let offsets_len = spatial_offset_lut_len(SEARCH_RADIUS);
    let table: Vec<f32> = (0..offsets_len).map(|index| 0.32 + 0.05 * index as f32).collect();
    let offset_index = spatial_offset_index(SEARCH_RADIUS, 1, -2);
    let entry = table[offset_index as usize];
    let noise_words = nlm_noise_words(DERIVED_H2_INV_NORM, H2_INV_NORM, NOISE_OFFSET);

    for patch_radius in PATCH_RADII {
        let shape = BoxShape {
            width: WIDTH,
            height: HEIGHT,
            patch_radius,
        };
        let weights = rust_gpu_vertical_weight(&gpu, shape, &row_sums, &noise_words, &table, offset_index)
            .expect("the vertical weight queues");
        let expected = host_vertical_weight(&row_sums, shape, H2_INV_NORM, entry);

        for (pixel, (&actual, &want)) in weights.iter().zip(&expected).enumerate() {
            let what = format!("patch {patch_radius}, pixel {pixel}");
            assert_close(actual, want, &what);
        }
    }
}

#[test]
fn the_paired_vertical_weight_reads_the_strength_and_offset_words_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (q_x, q_y) = (1i32, -1i32);
    let forward_sums = hashed_plane(2);
    let backward_sums = hashed_plane(3);
    let frame = hashed_plane(4);
    let geometry = plane_geometry(WIDTH, HEIGHT);
    let pixels = geometry.pixels() as usize;
    let noise_words = nlm_noise_words(DERIVED_H2_INV_NORM, H2_INV_NORM, NOISE_OFFSET);
    let start = HostAccum {
        accum: vec![0.0; pixels],
        weight_sum: vec![0.0; pixels],
        max_weight: vec![0.0; pixels],
    };

    for patch_radius in PATCH_RADII {
        let launch = PairLaunch {
            geometry,
            patch_radius,
            hsum_fwd: &forward_sums,
            hsum_bwd: &backward_sums,
            ring: &frame,
            start: &start,
            confidence: None,
            noise: &noise_words,
            frames: (0, 0),
            offset: (q_x, q_y),
        };
        let sums = rust_gpu_vweight_pair(&gpu, &launch).expect("the paired vertical weight queues");
        let shape = BoxShape {
            width: WIDTH,
            height: HEIGHT,
            patch_radius,
        };

        for y in 0..HEIGHT as i32 {
            for x in 0..WIDTH as i32 {
                let forward_sum = shape.column_sum(&forward_sums, x, y);
                let backward_sum = shape.column_sum(&backward_sums, x - q_x, y - q_y);
                let forward = host_welsch_weight(forward_sum, H2_INV_NORM, NOISE_OFFSET);
                let backward = host_welsch_weight(backward_sum, H2_INV_NORM, NOISE_OFFSET);
                let pixel = y as usize * WIDTH as usize + x as usize;
                let what = format!("patch {patch_radius}, pixel {x}, {y}");

                assert_close(sums.weight_sum[pixel], forward + backward, &what);
                assert_close(sums.max_weight[pixel], forward.max(backward), &what);
            }
        }
    }
}

/// The planes one parity frame size feeds the kernels.
struct ParityPlanes {
    /// The luma ring the distances come from.
    luma_ring: Vec<f32>,
    /// The chroma ring of the same size.
    chroma_ring: Vec<f32>,
    /// The forward distances of the luma ring.
    distance_fwd: Vec<f32>,
    /// The backward distances of the luma ring.
    distance_bwd: Vec<f32>,
}

fn parity_planes(width: u32, height: u32) -> ParityPlanes {
    let luma = NlmGeometry {
        width,
        height,
        channels: 1,
    };
    let luma_ring = noisy_ring(width, height, 1, RING_FRAMES, 21);
    let chroma_ring = noisy_ring(width, height, 2, RING_FRAMES, 22);
    let distances = host_distance_pair(&luma_ring, luma, FRAME_T, FRAME_FWD, FRAME_BWD, PARITY_OFFSET);

    ParityPlanes {
        luma_ring,
        chroma_ring,
        distance_fwd: distances.forward,
        distance_bwd: distances.backward,
    }
}

#[test]
fn horizontal_sum_matches_host_reference() {
    let gpu = test_gpu_client();

    for (width, height) in &NLM_PARITY_SIZES[1..] {
        let planes = parity_planes(*width, *height);

        for patch_radius in REFERENCE_PATCH_RADII {
            let shape = BoxShape {
                width: *width,
                height: *height,
                patch_radius,
            };
            let expected = host_horizontal_sum(&planes.distance_fwd, shape);
            let got = rust_gpu_horizontal_sum(&gpu, shape, &planes.distance_fwd);
            let got = got.expect("the horizontal sum queues");
            let label = format!("{shape:?}");
            assert_sum_parity(gpu.api(), &label, &expected, &got);

            let expected_bwd = host_horizontal_sum(&planes.distance_bwd, shape);
            let pair = rust_gpu_horizontal_sum_pair(&gpu, shape, &planes.distance_fwd, &planes.distance_bwd)
                .expect("the paired horizontal sum queues");
            let fwd_label = format!("{shape:?} pair forward");
            let bwd_label = format!("{shape:?} pair backward");
            assert_sum_parity(gpu.api(), &fwd_label, &expected, &pair.forward);
            assert_sum_parity(gpu.api(), &bwd_label, &expected_bwd, &pair.backward);
        }
    }
}

/// Every pixel index [vertical_sum_matches_host_reference] probes.
///
/// The probes spread evenly over the frame and add the corners and the middles of the last row and
/// the last column.
fn probed_pixels(width: u32, height: u32) -> Vec<usize> {
    let width = width as usize;
    let height = height as usize;
    let pixels = width * height;
    let stride = (pixels / PROBED_PIXELS).max(1);
    let last_row = (height - 1) * width;
    let edges = [
        0,
        width - 1,
        last_row,
        pixels - 1,
        last_row + width / 2,
        (height / 2) * width + width - 1,
    ];

    let mut probes: Vec<usize> = (0..pixels).step_by(stride).collect();
    probes.extend(edges);
    probes.sort_unstable();
    probes.dedup();

    probes
}

/// Pins each probed sum to the host's bits through a 0-or-1 weight gate, on Vulkan only.
#[test]
fn vertical_sum_matches_host_reference() {
    let gpu = test_gpu_client();
    if !is_bit_exact(gpu.api()) {
        return;
    }

    for (width, height) in &NLM_PARITY_SIZES[1..] {
        let planes = parity_planes(*width, *height);

        for patch_radius in REFERENCE_PATCH_RADII {
            let shape = BoxShape {
                width: *width,
                height: *height,
                patch_radius,
            };
            let row_sums = host_horizontal_sum(&planes.distance_fwd, shape);
            let expected = host_vertical_sum(&row_sums, shape);
            let noise_words = nlm_noise_words(DERIVED_H2_INV_NORM, GATE_STRENGTH, 0.0);

            for probe in probed_pixels(*width, *height) {
                let sum = expected[probe];
                let below = sum.next_down();

                for offset in [sum, below] {
                    let table = [offset];
                    let gates = rust_gpu_vertical_weight(&gpu, shape, &row_sums, &noise_words, &table, 0);
                    let gates = gates.expect("the vertical weight queues");

                    let wrong = expected.iter().zip(&gates).position(|(&host_sum, &gate)| {
                        let open = host_sum <= offset;
                        let want: f32 = if open { 1.0 } else { 0.0 };
                        want.to_bits() != gate.to_bits()
                    });
                    if let Some(pixel) = wrong {
                        let host_sum = expected[pixel];
                        let gate = gates[pixel];
                        panic!("{shape:?}: pixel {pixel} with host sum {host_sum} gates {gate} at {offset}");
                    }
                }
            }
        }
    }
}

/// Panics on the first word of field `field` in records of `fields` words that falls outside `bound`.
fn assert_host_field(
    label: &str,
    expected: &[f32],
    got: &[f32],
    fields: usize,
    field: usize,
    bound: FieldBound,
) {
    assert_eq!(expected.len(), got.len(), "{label}: the lengths differ");

    let pairs = expected.iter().zip(got).skip(field).step_by(fields);
    for (record, (&host, &kernel)) in pairs.enumerate() {
        if !bound.allows(host, kernel) {
            panic!("{label}: record {record} expected {host}, got {kernel}, outside {bound:?}");
        }
    }
}

#[test]
fn vertical_weight_matches_host_reference() {
    let gpu = test_gpu_client();
    let table = spatial_table();
    let entry = table[TABLE_INDEX as usize];
    let noise_words = nlm_noise_words(DERIVED_H2_INV_NORM, PARITY_H2_INV_NORM, NOISE_OFFSET);
    let bound = FieldBound::relative(HOST_WEIGHT_RELATIVE);

    for (width, height) in &NLM_PARITY_SIZES[1..] {
        let planes = parity_planes(*width, *height);

        for patch_radius in REFERENCE_PATCH_RADII {
            let shape = BoxShape {
                width: *width,
                height: *height,
                patch_radius,
            };
            let row_sums = host_horizontal_sum(&planes.distance_fwd, shape);
            let expected = host_vertical_weight(&row_sums, shape, PARITY_H2_INV_NORM, entry);
            let got = rust_gpu_vertical_weight(&gpu, shape, &row_sums, &noise_words, &table, TABLE_INDEX);
            let got = got.expect("the vertical weight queues");

            let label = format!("{shape:?} vertical weight");
            assert_host_field(&label, &expected, &got, 1, 0, bound);
        }
    }
}

/// Starts the largest weights at zero, so each one shows the larger of the pair's own weights.
fn check_pair_host_reference(gpu: &GpuClient, shape: BoxShape, planes: &ParityPlanes) {
    let noise_words = nlm_noise_words(DERIVED_H2_INV_NORM, PARITY_H2_INV_NORM, NOISE_OFFSET);
    let hsum_fwd = host_horizontal_sum(&planes.distance_fwd, shape);
    let hsum_bwd = host_horizontal_sum(&planes.distance_bwd, shape);
    let grid = confidence_grid(shape.width, shape.height);

    for (channels, ring) in [(1, &planes.luma_ring), (2, &planes.chroma_ring)] {
        let geometry = NlmGeometry {
            width: shape.width,
            height: shape.height,
            channels,
        };
        let mut start = accum_start(geometry, 41);
        start.max_weight.fill(0.0);

        for confidence in [None, Some(&grid)] {
            let launch = PairLaunch {
                geometry,
                patch_radius: shape.patch_radius,
                hsum_fwd: &hsum_fwd,
                hsum_bwd: &hsum_bwd,
                ring,
                start: &start,
                confidence,
                noise: &noise_words,
                frames: (FRAME_FWD, FRAME_BWD),
                offset: PARITY_OFFSET,
            };
            let on = confidence.is_some();
            let label = format!("{shape:?} paired weights, {channels} channels, confidence {on}");

            let expected = host_vweight_pair_accumulate(&launch);
            let got = rust_gpu_vweight_pair(gpu, &launch);
            let got = got.expect("the paired vertical weight queues");

            let lanes = channels as usize;
            for (lane, bound) in ACCUM_LANE_BOUNDS.iter().take(lanes).enumerate() {
                let accum_label = format!("{label}, accum lane {lane}");
                assert_host_field(&accum_label, &expected.accum, &got.accum, lanes, lane, *bound);
            }

            let weight_sum_label = format!("{label}, weight sum");
            let max_weight_label = format!("{label}, max weight");
            assert_host_field(
                &weight_sum_label,
                &expected.weight_sum,
                &got.weight_sum,
                1,
                0,
                WEIGHT_SUM_BOUND,
            );
            assert_host_field(
                &max_weight_label,
                &expected.max_weight,
                &got.max_weight,
                1,
                0,
                MAX_WEIGHT_BOUND,
            );
        }
    }
}

#[test]
fn vweight_pair_accumulate_matches_host_reference() {
    let gpu = test_gpu_client();

    for (width, height) in &NLM_PARITY_SIZES[2..] {
        let planes = parity_planes(*width, *height);

        for patch_radius in REFERENCE_PATCH_RADII {
            let shape = BoxShape {
                width: *width,
                height: *height,
                patch_radius,
            };
            check_pair_host_reference(&gpu, shape, &planes);
        }
    }
}

#[test]
fn separable_wrappers_refuse_radii_outside_every_bucket() {
    let gpu = test_gpu_client();
    let geometry = plane_geometry(WIDTH, HEIGHT);
    let words = unwritten(geometry.pixels() as usize);
    let plane = gpu.upload(&words).expect("the plane uploads");
    let accum = AccumBuffers {
        accum: gpu.upload(&words).expect("the accumulator uploads"),
        weight_sum: gpu.upload(&words).expect("the weight sums upload"),
        max_weight: gpu.upload(&words).expect("the largest weights upload"),
    };

    for patch_radius in [8, 17] {
        let horizontal = run_horizontal_sum(&gpu, geometry, patch_radius, &plane, &plane);
        let vertical = run_vertical_weight(&gpu, geometry, patch_radius, &plane, &plane, &plane, &plane, 0);
        let horizontal_pair =
            run_horizontal_sum_pair(&gpu, geometry, patch_radius, &plane, &plane, &plane, &plane);
        let vertical_pair = run_vweight_pair_accumulate(
            &gpu,
            geometry,
            patch_radius,
            &plane,
            &plane,
            &plane,
            &accum,
            None,
            &plane,
            (0, 0),
            (0, 0),
        );

        let results = [horizontal, vertical, horizontal_pair, vertical_pair];
        for result in results {
            let refused = matches!(result, Err(GpuError::MissingVariant { .. }));
            assert!(refused, "patch {patch_radius} gave {result:?}");
        }
    }
}

#[test]
fn vweight_pair_accumulate_refuses_three_channels() {
    let gpu = test_gpu_client();
    let geometry = NlmGeometry {
        width: WIDTH,
        height: HEIGHT,
        channels: 3,
    };
    let words = unwritten(geometry.frame_words() as usize);
    let plane = gpu.upload(&words).expect("the plane uploads");
    let accum = AccumBuffers {
        accum: gpu.upload(&words).expect("the accumulator uploads"),
        weight_sum: gpu.upload(&words).expect("the weight sums upload"),
        max_weight: gpu.upload(&words).expect("the largest weights upload"),
    };

    let result = run_vweight_pair_accumulate(
        &gpu,
        geometry,
        9,
        &plane,
        &plane,
        &plane,
        &accum,
        None,
        &plane,
        (0, 0),
        (0, 0),
    );

    let refused = matches!(result, Err(GpuError::ChannelCount { .. }));
    assert!(refused, "three channels gave {result:?}");
}
