use std::collections::HashSet;

use crate::grain::consts::AR_COEFFS;
use crate::grain::repeat::{block_offsets, row_seed};
use crate::grain::seeds::{FGSE_SEEDS, SeedSigmas, fresh_seed};
use crate::grain::template::{ChromaPlane, TemplatePlane, luma_template, seed_sigma};

/// Weight 71 on the left neighbour at shift 7, the rest 0.
fn left_neighbour_coeffs() -> [i32; AR_COEFFS] {
    let mut coeffs = [0; AR_COEFFS];
    coeffs[AR_COEFFS - 1] = 71;

    coeffs
}

/// The population std of the 64x64 luma interior starting at row and column 9.
fn interior_std(template: &[i32], cols: usize) -> f64 {
    let mut values = Vec::new();
    for row in 9..73 {
        for col in 9..73 {
            values.push(template[row * cols + col] as f64);
        }
    }

    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let squares: f64 = values.iter().map(|value| (value - mean) * (value - mean)).sum();

    (squares / count).sqrt()
}

#[test]
fn the_list_holds_135_distinct_seeds_without_zero() {
    let unique: HashSet<u16> = FGSE_SEEDS.iter().copied().collect();

    assert_eq!(unique.len(), 135);
    assert!(!unique.contains(&0));
}

#[test]
fn the_list_starts_in_the_fixed_shuffled_order() {
    assert_eq!(
        FGSE_SEEDS[..8],
        [61758, 21942, 3209, 40332, 9033, 9678, 5211, 8117]
    );
}

#[test]
fn fresh_seeds_cycle_the_list_by_frame() {
    assert_eq!(fresh_seed(0), 61758);
    assert_eq!(fresh_seed(1), 21942);
    assert_eq!(fresh_seed(135), 61758);
    assert_eq!(fresh_seed(136), 21942);
}

/// Computes `(max_xy_horiz, max_axis_horiz, max_xy_vert)` consecutive identical AV1 block-offset
/// runs for `seed` across `rows` by `cols` 32x32 blocks.
fn max_lfsr_runs(seed: u16, rows: u32, cols: usize) -> (usize, usize, usize) {
    let mut max_xy_horiz = 0usize;
    let mut max_axis_horiz = 0usize;
    let mut max_xy_vert = 0usize;
    let mut prev_row: Vec<(usize, usize)> = Vec::new();
    let mut vert_runs = vec![1usize; cols];

    for row in 0..rows {
        let offsets = block_offsets(seed, row, cols);
        let mut run_xy = 1usize;
        let mut run_x = 1usize;
        let mut run_y = 1usize;

        for col in 1..cols {
            let prev = offsets[col - 1];
            let curr = offsets[col];

            run_xy = if curr == prev { run_xy + 1 } else { 1 };
            run_x = if curr.0 == prev.0 { run_x + 1 } else { 1 };
            run_y = if curr.1 == prev.1 { run_y + 1 } else { 1 };

            max_xy_horiz = max_xy_horiz.max(run_xy);
            max_axis_horiz = max_axis_horiz.max(run_x).max(run_y);
        }

        if !prev_row.is_empty() {
            for col in 0..cols {
                if offsets[col] == prev_row[col] {
                    vert_runs[col] += 1;
                } else {
                    vert_runs[col] = 1;
                }

                max_xy_vert = max_xy_vert.max(vert_runs[col]);
            }
        } else if cols > 0 {
            max_xy_vert = max_xy_vert.max(1);
        }

        prev_row = offsets;
    }

    (max_xy_horiz, max_axis_horiz, max_xy_vert)
}

#[test]
fn every_listed_seed_satisfies_av1_lfsr_and_chroma_mask_invariants() {
    assert_eq!(FGSE_SEEDS.len(), 135, "FGSE_SEEDS must contain 135 seeds");

    let unique: HashSet<u16> = FGSE_SEEDS.iter().copied().collect();
    assert_eq!(unique.len(), 135, "FGSE_SEEDS must not contain duplicate seeds");

    let cb_mask = ChromaPlane::Cb.seed_mask();
    let cr_mask = ChromaPlane::Cr.seed_mask();

    for &seed in &FGSE_SEEDS {
        assert_ne!(seed, 0, "seed must be non-zero");
        assert_ne!(seed ^ cb_mask, 0, "seed {seed} cancels Cb seed mask");
        assert_ne!(seed ^ cr_mask, 0, "seed {seed} cancels Cr seed mask");

        for row in 0..256u32 {
            let initial = row_seed(seed, row);
            assert_ne!(initial, 0, "seed {seed} produces zero row_seed at row {row}");
            assert_eq!(
                row_seed(seed, row + 256),
                initial,
                "row_seed must wrap modulo 256 for seed {seed} row {row}"
            );
        }

        let (uhd_xy_h, uhd_axis_h, uhd_xy_v) = max_lfsr_runs(seed, 68, 120);
        assert!(
            uhd_xy_h <= 3 && uhd_axis_h <= 7 && uhd_xy_v <= 2,
            "seed {seed} failed 4K UHD LFSR bounds: xy_h={uhd_xy_h}, axis_h={uhd_axis_h}, xy_v={uhd_xy_v}"
        );

        let (hd_xy_h, hd_axis_h, _) = max_lfsr_runs(seed, 34, 60);
        assert!(
            hd_xy_h <= 2 && hd_axis_h <= 7,
            "seed {seed} failed 1080p LFSR bounds: xy_h={hd_xy_h}, axis_h={hd_axis_h}"
        );

        let (dci_xy_h, dci_axis_h, _) = max_lfsr_runs(seed, 68, 128);
        assert!(
            dci_xy_h <= 3 && dci_axis_h <= 7,
            "seed {seed} failed 4K DCI LFSR bounds: xy_h={dci_xy_h}, axis_h={dci_axis_h}"
        );
    }

    assert!(!FGSE_SEEDS.contains(&28), "seed 28 must not be in FGSE_SEEDS");
    assert_eq!(
        block_offsets(28, 21, 60)[36..42],
        [(9, 9); 6],
        "seed 28 must reproduce the 6-block (9, 9) LFSR lock at row 21"
    );

    let (bad_xy_h, bad_axis_h, _) = max_lfsr_runs(28, 34, 60);
    assert_eq!(bad_xy_h, 6, "seed 28 1080p horizontal (tx, ty) lock length");
    assert_eq!(bad_axis_h, 10, "seed 28 1080p horizontal single-axis lock length");
}

#[test]
fn seed_sigma_is_the_std_of_that_seeds_luma_interior() {
    let coeffs = left_neighbour_coeffs();
    let template = luma_template(&coeffs, 7, 0, 4);
    let expected = interior_std(&template, 82);
    let sigma = seed_sigma(&coeffs, 7, 0, TemplatePlane::Luma, 4);

    assert!((sigma - expected).abs() < 1e-9);
}

#[test]
fn chroma_planes_read_different_templates_for_one_seed() {
    let coeffs = left_neighbour_coeffs();
    let cb = seed_sigma(&coeffs, 7, 0, TemplatePlane::Chroma(ChromaPlane::Cb), 4);
    let cr = seed_sigma(&coeffs, 7, 0, TemplatePlane::Chroma(ChromaPlane::Cr), 4);

    assert_ne!(cb, cr);
}

#[test]
fn the_cache_holds_one_value_per_weights_plane_and_seed() {
    let coeffs = left_neighbour_coeffs();
    let mut sigmas = SeedSigmas::new();
    let first = sigmas.sigma(&coeffs, 7, 0, TemplatePlane::Luma, 4);
    let again = sigmas.sigma(&coeffs, 7, 0, TemplatePlane::Luma, 4);
    sigmas.sigma(&coeffs, 7, 0, TemplatePlane::Luma, 48);

    assert_eq!(first, again);
    assert_eq!(sigmas.len(), 2);
}
