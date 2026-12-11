use cubecl::prelude::*;

use super::{gpu_sums, read_gpu_sums};
use crate::gpu::parity::{
    FieldBound,
    assert_field_parity,
    assert_sum_parity,
    cubecl_client,
    is_bit_exact,
    read_cubecl,
};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::nlmeans::gpu::separable::{
    run_horizontal_sum,
    run_horizontal_sum_pair,
    run_vertical_weight,
    run_vweight_pair_accumulate,
};
use crate::nlmeans::gpu::{AccumBuffers, ConfidenceViews, NlmGeometry};
use crate::nlmeans::kernels::tests::separable::{
    H2_INV_NORM,
    HEIGHT,
    NOISE_OFFSET,
    PairWeightCase,
    PairWeightSums,
    VerticalWeightCase,
    WIDTH,
    check_the_paired_vertical_weight_reads_the_strength_and_offset_words,
    check_the_vertical_weight_reads_the_strength_word_and_its_table_entry,
};
use crate::nlmeans::kernels::{
    nlm_horizontal_sum,
    nlm_horizontal_sum_pair,
    nlm_vertical_weight,
    nlm_vweight_pair_accumulate,
};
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
use crate::nlmeans::tests::reference::{HostAccum, NLM_PARITY_SIZES, noisy_ring};
use crate::nlmeans::{BLOCK_X, BLOCK_Y};
use crate::noise::tests::nlm_noise_words;
use crate::noise::{DERIVED_H2_INV_NORM, DERIVED_WORDS};
use crate::testing::test_gpu_client;
use crate::tune::gpu::bind;
use crate::tune::tests::fixtures::{hashed_unit, upload};

/// The patch radii the parity cases run, the first and last of each bucket.
const PARITY_PATCH_RADII: [u32; 4] = [9, 12, 13, 16];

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

/// The confidence words and grid a CubeCL paired launch binds.
struct CubeclConfidence<'a> {
    /// The forward neighbour's confidence, one word per block.
    forward: &'a [f32],
    /// The backward neighbour's confidence, one word per block.
    backward: &'a [f32],
    /// Whether the kernel scales its weights by the grid.
    enabled: bool,
    /// The pixels between neighbouring blocks.
    step: u32,
    /// The blocks across the frame.
    blocks_x: u32,
    /// The blocks down the frame.
    blocks_y: u32,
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

fn cube_count(width: u32, height: u32) -> CubeCount {
    let cubes_x = width.div_ceil(BLOCK_X);
    let cubes_y = height.div_ceil(BLOCK_Y);

    CubeCount::new_2d(cubes_x, cubes_y)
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

fn cubecl_horizontal_sum(client: &Client, shape: BoxShape, plane: &[f32]) -> Vec<f32> {
    let pixels = plane.len();
    let bytes = size_of_val(plane);
    let input = upload(client, plane);
    let output = client.empty(bytes);
    let input_arg = bind(&input, pixels);
    let output_arg = bind(&output, pixels);
    let cubes = cube_count(shape.width, shape.height);

    unsafe {
        nlm_horizontal_sum::launch_unchecked(
            client,
            cubes,
            CubeDim::new_2d(BLOCK_X, BLOCK_Y),
            input_arg,
            output_arg,
            shape.width,
            shape.height,
            shape.patch_radius,
            BLOCK_X,
            BLOCK_Y,
        );
    }

    read_cubecl(client, output)
}

fn cubecl_vertical_weight(
    client: &Client,
    shape: BoxShape,
    row_sums: &[f32],
    noise_words: &[f32],
) -> Vec<f32> {
    let pixels = row_sums.len();
    let table = spatial_table();
    let bytes = size_of_val(row_sums);
    let input = upload(client, row_sums);
    let output = client.empty(bytes);
    let noise = upload(client, noise_words);
    let offsets = upload(client, &table);
    let input_arg = bind(&input, pixels);
    let output_arg = bind(&output, pixels);
    let noise_arg = bind(&noise, noise_words.len());
    let offsets_arg = bind(&offsets, table.len());
    let cubes = cube_count(shape.width, shape.height);

    unsafe {
        nlm_vertical_weight::launch_unchecked(
            client,
            cubes,
            CubeDim::new_2d(BLOCK_X, BLOCK_Y),
            input_arg,
            output_arg,
            noise_arg,
            offsets_arg,
            TABLE_INDEX,
            shape.width,
            shape.height,
            shape.patch_radius,
            BLOCK_X,
            BLOCK_Y,
        );
    }

    read_cubecl(client, output)
}

fn cubecl_horizontal_sum_pair(
    client: &Client,
    shape: BoxShape,
    plane_fwd: &[f32],
    plane_bwd: &[f32],
) -> RowSumPair {
    let pixels = plane_fwd.len();
    let bytes = size_of_val(plane_fwd);
    let input_fwd = upload(client, plane_fwd);
    let input_bwd = upload(client, plane_bwd);
    let output_fwd = client.empty(bytes);
    let output_bwd = client.empty(bytes);
    let input_fwd_arg = bind(&input_fwd, pixels);
    let input_bwd_arg = bind(&input_bwd, pixels);
    let output_fwd_arg = bind(&output_fwd, pixels);
    let output_bwd_arg = bind(&output_bwd, pixels);
    let cubes = cube_count(shape.width, shape.height);

    unsafe {
        nlm_horizontal_sum_pair::launch_unchecked(
            client,
            cubes,
            CubeDim::new_2d(BLOCK_X, BLOCK_Y),
            input_fwd_arg,
            input_bwd_arg,
            output_fwd_arg,
            output_bwd_arg,
            shape.width,
            shape.height,
            shape.patch_radius,
            BLOCK_X,
            BLOCK_Y,
        );
    }

    let forward = read_cubecl(client, output_fwd);
    let backward = read_cubecl(client, output_bwd);
    RowSumPair { forward, backward }
}

fn cubecl_vweight_pair(client: &Client, launch: &PairLaunch) -> HostAccum {
    let geometry = launch.geometry;
    let pixels = geometry.pixels() as usize;
    let words = geometry.frame_words() as usize;
    let channels = geometry.channels as usize;

    let hsum_fwd = upload(client, launch.hsum_fwd);
    let hsum_bwd = upload(client, launch.hsum_bwd);
    let input = upload(client, launch.ring);
    let accum = upload(client, &launch.start.accum);
    let weight_sum = upload(client, &launch.start.weight_sum);
    let max_weight = upload(client, &launch.start.max_weight);
    let noise = upload(client, launch.noise);

    let placeholder = [1.0_f32];
    let mut confidence = CubeclConfidence {
        forward: &placeholder,
        backward: &placeholder,
        enabled: false,
        step: 1,
        blocks_x: 1,
        blocks_y: 1,
    };
    if let Some(grid) = launch.confidence {
        confidence = CubeclConfidence {
            forward: &grid.forward,
            backward: &grid.backward,
            enabled: true,
            step: grid.step,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
        };
    }

    let conf_fwd = upload(client, confidence.forward);
    let conf_bwd = upload(client, confidence.backward);

    let hsum_fwd_arg = bind(&hsum_fwd, pixels);
    let hsum_bwd_arg = bind(&hsum_bwd, pixels);
    let input_vectors = launch.ring.len() / channels;
    let input_arg = bind(&input, input_vectors);
    let accum_arg = bind(&accum, pixels);
    let weight_sum_arg = bind(&weight_sum, pixels);
    let max_weight_arg = bind(&max_weight, pixels);
    let conf_fwd_arg = bind(&conf_fwd, confidence.forward.len());
    let conf_bwd_arg = bind(&conf_bwd, confidence.backward.len());
    let noise_arg = bind(&noise, DERIVED_WORDS as usize);
    let cubes = cube_count(geometry.width, geometry.height);
    let (frame_fwd, frame_bwd) = launch.frames;
    let (q_x, q_y) = launch.offset;

    unsafe {
        nlm_vweight_pair_accumulate::launch_unchecked(
            client,
            cubes,
            CubeDim::new_2d(BLOCK_X, BLOCK_Y),
            channels,
            hsum_fwd_arg,
            hsum_bwd_arg,
            input_arg,
            accum_arg,
            weight_sum_arg,
            max_weight_arg,
            conf_fwd_arg,
            conf_bwd_arg,
            confidence.enabled,
            frame_fwd,
            frame_bwd,
            q_x,
            q_y,
            noise_arg,
            geometry.width,
            geometry.height,
            launch.patch_radius,
            BLOCK_X,
            BLOCK_Y,
            confidence.step,
            confidence.blocks_x,
            confidence.blocks_y,
        );
    }

    let accum_words = read_cubecl(client, accum);
    let weight_sum = read_cubecl(client, weight_sum);
    let max_weight = read_cubecl(client, max_weight);
    assert_eq!(
        accum_words.len(),
        words,
        "the accumulator holds one word per channel"
    );

    HostAccum {
        accum: accum_words,
        weight_sum,
        max_weight,
    }
}

fn vertical_weight_on_rust_gpu(case: &VerticalWeightCase) -> Vec<f32> {
    let gpu = test_gpu_client();
    let shape = BoxShape {
        width: WIDTH,
        height: HEIGHT,
        patch_radius: case.patch_radius,
    };
    let noise_words = nlm_noise_words(DERIVED_H2_INV_NORM, H2_INV_NORM, NOISE_OFFSET);
    let weights = rust_gpu_vertical_weight(
        &gpu,
        shape,
        case.row_sums,
        &noise_words,
        case.table,
        case.offset_index,
    );

    weights.expect("the vertical weight queues")
}

fn pair_weight_on_rust_gpu(case: &PairWeightCase) -> PairWeightSums {
    let gpu = test_gpu_client();
    let geometry = plane_geometry(WIDTH, HEIGHT);
    let pixels = geometry.pixels() as usize;
    let noise_words = nlm_noise_words(DERIVED_H2_INV_NORM, H2_INV_NORM, NOISE_OFFSET);
    let start = HostAccum {
        accum: vec![0.0; pixels],
        weight_sum: vec![0.0; pixels],
        max_weight: vec![0.0; pixels],
    };
    let launch = PairLaunch {
        geometry,
        patch_radius: case.patch_radius,
        hsum_fwd: case.forward_sums,
        hsum_bwd: case.backward_sums,
        ring: case.frame,
        start: &start,
        confidence: None,
        noise: &noise_words,
        frames: (0, 0),
        offset: (case.q_x, case.q_y),
    };

    let sums = rust_gpu_vweight_pair(&gpu, &launch);
    let sums = sums.expect("the paired vertical weight queues");

    PairWeightSums {
        weight_sum: sums.weight_sum,
        max_weight: sums.max_weight,
    }
}

#[test]
fn the_vertical_weight_reads_the_strength_word_and_its_table_entry_on_rust_gpu() {
    check_the_vertical_weight_reads_the_strength_word_and_its_table_entry(vertical_weight_on_rust_gpu);
}

#[test]
fn the_paired_vertical_weight_reads_the_strength_and_offset_words_on_rust_gpu() {
    check_the_paired_vertical_weight_reads_the_strength_and_offset_words(pair_weight_on_rust_gpu);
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

fn check_horizontal_parity(cubecl: &Client, gpu: &GpuClient, shape: BoxShape, planes: &ParityPlanes) {
    let api = gpu.api();
    let label = format!("{shape:?}");

    let expected = cubecl_horizontal_sum(cubecl, shape, &planes.distance_fwd);
    let got = rust_gpu_horizontal_sum(gpu, shape, &planes.distance_fwd);
    let got = got.expect("the horizontal sum queues");
    let sum_label = format!("{label} horizontal sum");
    assert_sum_parity(api, &sum_label, &expected, &got);

    let expected = cubecl_horizontal_sum_pair(cubecl, shape, &planes.distance_fwd, &planes.distance_bwd);
    let got = rust_gpu_horizontal_sum_pair(gpu, shape, &planes.distance_fwd, &planes.distance_bwd);
    let got = got.expect("the paired horizontal sum queues");
    let forward_label = format!("{label} paired horizontal sum forward");
    let backward_label = format!("{label} paired horizontal sum backward");
    assert_sum_parity(api, &forward_label, &expected.forward, &got.forward);
    assert_sum_parity(api, &backward_label, &expected.backward, &got.backward);
}

fn check_vertical_parity(cubecl: &Client, gpu: &GpuClient, shape: BoxShape, planes: &ParityPlanes) {
    let label = format!("{shape:?} vertical weight");
    let noise_words = nlm_noise_words(DERIVED_H2_INV_NORM, PARITY_H2_INV_NORM, NOISE_OFFSET);
    let table = spatial_table();
    let row_sums = host_horizontal_sum(&planes.distance_fwd, shape);

    let expected = cubecl_vertical_weight(cubecl, shape, &row_sums, &noise_words);
    let got = rust_gpu_vertical_weight(gpu, shape, &row_sums, &noise_words, &table, TABLE_INDEX);
    let got = got.expect("the vertical weight queues");
    assert_field_parity(gpu.api(), &label, &expected, &got, 1);
}

fn check_pair_parity(cubecl: &Client, gpu: &GpuClient, shape: BoxShape, planes: &ParityPlanes) {
    let api = gpu.api();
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
        let start = accum_start(geometry, 31);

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

            let expected = cubecl_vweight_pair(cubecl, &launch);
            let got = rust_gpu_vweight_pair(gpu, &launch);
            let got = got.expect("the paired vertical weight queues");

            let accum_label = format!("{label}, accum");
            let weight_sum_label = format!("{label}, weight sum");
            let max_weight_label = format!("{label}, max weight");
            assert_field_parity(api, &accum_label, &expected.accum, &got.accum, channels);
            assert_field_parity(api, &weight_sum_label, &expected.weight_sum, &got.weight_sum, 1);
            assert_field_parity(api, &max_weight_label, &expected.max_weight, &got.max_weight, 1);
        }
    }
}

#[test]
fn parity_covers_every_separable_bucket() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();

    for (width, height) in NLM_PARITY_SIZES {
        let planes = parity_planes(width, height);

        for patch_radius in PARITY_PATCH_RADII {
            let shape = BoxShape {
                width,
                height,
                patch_radius,
            };
            check_horizontal_parity(&cubecl, &gpu, shape, &planes);
            check_vertical_parity(&cubecl, &gpu, shape, &planes);
            check_pair_parity(&cubecl, &gpu, shape, &planes);
        }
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
