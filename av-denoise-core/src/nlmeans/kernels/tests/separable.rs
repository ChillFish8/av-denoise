use cubecl::prelude::*;

use crate::nlmeans::kernels::{nlm_vertical_weight, nlm_vweight_pair_accumulate};
use crate::nlmeans::tests::reference::host_welsch_weight;
use crate::nlmeans::tests::reference::separable::{BoxShape, host_vertical_weight};
use crate::nlmeans::{BLOCK_X, BLOCK_Y};
use crate::noise::tests::nlm_noise_buffer;
use crate::noise::{DERIVED_H2_INV_NORM, DERIVED_WORDS, spatial_offset_index, spatial_offset_lut_len};
use crate::tune::gpu::{bind, read_f32};
use crate::tune::tests::fixtures::{hashed_unit, upload};
use crate::tune::tests::runtime::test_client;

pub(crate) const WIDTH: u32 = 40;
pub(crate) const HEIGHT: u32 = 20;
const SEARCH_RADIUS: u32 = 3;

/// The smallest and largest patch radius the separable path runs.
pub(crate) const PATCH_RADII: [u32; 2] = [9, 16];

/// The strength word, distinct from [NOISE_OFFSET] and every table entry so a swap shows.
pub(crate) const H2_INV_NORM: f32 = 0.6;

/// The noise offset word, distinct from [H2_INV_NORM] and every table entry so a swap shows.
pub(crate) const NOISE_OFFSET: f32 = 1.13;

/// The largest relative gap a kernel weight may show against the host weight.
const MAX_RELATIVE: f32 = 1.0e-5;

/// One vertical weight launch over a [WIDTH] by [HEIGHT] plane.
///
/// The launch reads a derived buffer holding [H2_INV_NORM] and [NOISE_OFFSET].
pub(crate) struct VerticalWeightCase<'a> {
    /// The rows each column sum spans either side of its pixel.
    pub(crate) patch_radius: u32,
    /// The row sums the kernel adds down each column.
    pub(crate) row_sums: &'a [f32],
    /// The spatial table of noise offsets.
    pub(crate) table: &'a [f32],
    /// The table entry the kernel reads.
    pub(crate) offset_index: u32,
}

/// One paired vertical weight launch over a [WIDTH] by [HEIGHT] frame, into zeroed sums.
///
/// The launch reads a derived buffer holding [H2_INV_NORM] and [NOISE_OFFSET], with confidence off
/// and both neighbours in ring slot 0.
pub(crate) struct PairWeightCase<'a> {
    /// The rows each column sum spans either side of its pixel.
    pub(crate) patch_radius: u32,
    /// The forward neighbours' row sums.
    pub(crate) forward_sums: &'a [f32],
    /// The backward neighbours' row sums.
    pub(crate) backward_sums: &'a [f32],
    /// The one luma frame both neighbours read.
    pub(crate) frame: &'a [f32],
    /// The offset's column.
    pub(crate) q_x: i32,
    /// The offset's row.
    pub(crate) q_y: i32,
}

/// The weight sums a paired launch leaves behind.
pub(crate) struct PairWeightSums {
    /// The sum of each pixel's two weights.
    pub(crate) weight_sum: Vec<f32>,
    /// The larger of each pixel's two weights.
    pub(crate) max_weight: Vec<f32>,
}

fn plane_shape(patch_radius: u32) -> BoxShape {
    BoxShape {
        width: WIDTH,
        height: HEIGHT,
        patch_radius,
    }
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    let gap = (actual - expected).abs() / expected.abs();
    assert!(gap <= MAX_RELATIVE, "{what}: {actual} against {expected}");
}

fn cube_count() -> CubeCount {
    let cubes_x = WIDTH.div_ceil(BLOCK_X);
    let cubes_y = HEIGHT.div_ceil(BLOCK_Y);

    CubeCount::new_2d(cubes_x, cubes_y)
}

fn hashed_plane(seed: u32) -> Vec<f32> {
    (0..WIDTH * HEIGHT)
        .map(|index| hashed_unit(index, seed))
        .collect()
}

pub(crate) fn check_the_vertical_weight_reads_the_strength_word_and_its_table_entry(
    run: impl Fn(&VerticalWeightCase) -> Vec<f32>,
) {
    let row_sums = hashed_plane(1);
    let offsets_len = spatial_offset_lut_len(SEARCH_RADIUS);
    let table: Vec<f32> = (0..offsets_len).map(|index| 0.32 + 0.05 * index as f32).collect();
    let offset_index = spatial_offset_index(SEARCH_RADIUS, 1, -2);
    let entry = table[offset_index as usize];

    for patch_radius in PATCH_RADII {
        let case = VerticalWeightCase {
            patch_radius,
            row_sums: &row_sums,
            table: &table,
            offset_index,
        };
        let weights = run(&case);
        let shape = plane_shape(patch_radius);
        let expected = host_vertical_weight(&row_sums, shape, H2_INV_NORM, entry);

        for (pixel, (&actual, &want)) in weights.iter().zip(&expected).enumerate() {
            let what = format!("patch {patch_radius}, pixel {pixel}");
            assert_close(actual, want, &what);
        }
    }
}

pub(crate) fn check_the_paired_vertical_weight_reads_the_strength_and_offset_words(
    run: impl Fn(&PairWeightCase) -> PairWeightSums,
) {
    let (q_x, q_y) = (1i32, -1i32);
    let forward_sums = hashed_plane(2);
    let backward_sums = hashed_plane(3);
    let frame = hashed_plane(4);

    for patch_radius in PATCH_RADII {
        let case = PairWeightCase {
            patch_radius,
            forward_sums: &forward_sums,
            backward_sums: &backward_sums,
            frame: &frame,
            q_x,
            q_y,
        };
        let sums = run(&case);
        let shape = plane_shape(patch_radius);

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

fn cubecl_vertical_weight(case: &VerticalWeightCase) -> Vec<f32> {
    let client = test_client();
    let pixels = (WIDTH * HEIGHT) as usize;
    let input = upload(&client, case.row_sums);
    let output = client.empty(pixels * size_of::<f32>());
    let noise = nlm_noise_buffer(&client, DERIVED_H2_INV_NORM, H2_INV_NORM, NOISE_OFFSET);
    let offsets = upload(&client, case.table);
    let input_arg = bind(&input, pixels);
    let output_arg = bind(&output, pixels);
    let noise_arg = bind(&noise, DERIVED_WORDS as usize);
    let offsets_arg = bind(&offsets, case.table.len());
    let cubes = cube_count();

    unsafe {
        nlm_vertical_weight::launch_unchecked(
            &client,
            cubes,
            CubeDim::new_2d(BLOCK_X, BLOCK_Y),
            input_arg,
            output_arg,
            noise_arg,
            offsets_arg,
            case.offset_index,
            WIDTH,
            HEIGHT,
            case.patch_radius,
            BLOCK_X,
            BLOCK_Y,
        );
    }

    read_f32(&client, &output, pixels).expect("the weights read back")
}

fn cubecl_pair_weight(case: &PairWeightCase) -> PairWeightSums {
    let client = test_client();
    let pixels = (WIDTH * HEIGHT) as usize;
    let zeros = vec![0.0f32; pixels];

    let hsum_fwd = upload(&client, case.forward_sums);
    let hsum_bwd = upload(&client, case.backward_sums);
    let input = upload(&client, case.frame);
    let accum = upload(&client, &zeros);
    let weight_sum = upload(&client, &zeros);
    let max_weight = upload(&client, &zeros);
    let confidence = upload(&client, &[1.0f32]);
    let noise = nlm_noise_buffer(&client, DERIVED_H2_INV_NORM, H2_INV_NORM, NOISE_OFFSET);
    let hsum_fwd_arg = bind(&hsum_fwd, pixels);
    let hsum_bwd_arg = bind(&hsum_bwd, pixels);
    let input_arg = bind(&input, pixels);
    let accum_arg = bind(&accum, pixels);
    let weight_sum_arg = bind(&weight_sum, pixels);
    let max_weight_arg = bind(&max_weight, pixels);
    let conf_fwd_arg = bind(&confidence, 1);
    let conf_bwd_arg = bind(&confidence, 1);
    let noise_arg = bind(&noise, DERIVED_WORDS as usize);
    let cubes = cube_count();

    unsafe {
        nlm_vweight_pair_accumulate::launch_unchecked(
            &client,
            cubes,
            CubeDim::new_2d(BLOCK_X, BLOCK_Y),
            1,
            hsum_fwd_arg,
            hsum_bwd_arg,
            input_arg,
            accum_arg,
            weight_sum_arg,
            max_weight_arg,
            conf_fwd_arg,
            conf_bwd_arg,
            false,
            0u32,
            0u32,
            case.q_x,
            case.q_y,
            noise_arg,
            WIDTH,
            HEIGHT,
            case.patch_radius,
            BLOCK_X,
            BLOCK_Y,
            1u32,
            1u32,
            1u32,
        );
    }

    let weight_sum = read_f32(&client, &weight_sum, pixels).expect("the weight sums read back");
    let max_weight = read_f32(&client, &max_weight, pixels).expect("the maxima read back");

    PairWeightSums {
        weight_sum,
        max_weight,
    }
}

#[test]
fn the_vertical_weight_reads_the_strength_word_and_its_table_entry() {
    check_the_vertical_weight_reads_the_strength_word_and_its_table_entry(cubecl_vertical_weight);
}

#[test]
fn the_paired_vertical_weight_reads_the_strength_and_offset_words() {
    check_the_paired_vertical_weight_reads_the_strength_and_offset_words(cubecl_pair_weight);
}
