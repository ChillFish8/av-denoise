use super::synthetic::{
    add_group_record,
    ar_field,
    autocov_of,
    chroma_chunk,
    chroma_options,
    chunk_at,
    clear_pixels,
    fit_measured,
    fresh_runs,
    gaussian_field,
    grain_record,
    set_luma_sigma,
    table_chunk,
};
use crate::grain::chunk::GrainChunk;
use crate::grain::consts::{
    AR_COEFFS,
    AR_OFFSETS,
    BUCKETS_PER_GROUP,
    CHUNK_FRAMES,
    CURVE_KNOTS,
    CURVE_LUMA_KNOTS,
};
use crate::grain::fit::{bucket_edges, bucket_of};
use crate::grain::segment::{FittedEntry, SceneGrain, fit_scenes, segment_scene};
use crate::grain::table::FitOptions;
use crate::grain::template::{ChromaPlane, TemplatePlane, seed_sigma};

/// A source bucket whose midpoint doubled lands in the first bucket of a strength group.
const EDGE_BUCKET: usize = 37;

/// Fits the scenes with chroma on and every measured part of the grain kept.
fn fit_with_chroma(scenes: &[SceneGrain]) -> Vec<FittedEntry> {
    let options = chroma_options();
    let runs = fresh_runs(scenes);
    let scenes: Vec<&SceneGrain> = scenes.iter().collect();

    fit_scenes(&scenes, &options, &runs)
}

/// Fits one chunk as its own scene and gives its first frame's entry.
fn fit_chunk(chunk: GrainChunk) -> FittedEntry {
    let scene = scene_of(0, vec![chunk]);
    let options = FitOptions::default();

    let runs = fresh_runs(std::slice::from_ref(&scene));
    let mut entries = fit_scenes(&[&scene], &options, &runs);
    assert_eq!(entries.len(), CHUNK_FRAMES as usize);

    entries.remove(0)
}

/// The entry of `entries` that starts at `frame`.
fn entry_at(entries: &[FittedEntry], frame: u64) -> &FittedEntry {
    entries
        .iter()
        .find(|entry| entry.first_frame == frame)
        .expect("an entry at the frame")
}

/// The whole-field std each point decodes to at the entry's own seed, with half a scaling step.
///
/// `plane` is `None` for luma, else the chroma plane whose points are read.
fn decoded_stds(entry: &FittedEntry, plane: Option<ChromaPlane>) -> Vec<(f64, f64)> {
    let (coeffs, points, template_plane) = match plane {
        None => (&entry.ar_coeffs, &entry.points, TemplatePlane::Luma),
        Some(chroma_plane) => {
            let planes = entry.chroma.as_ref().expect("both chroma planes");
            let plane_entry = &planes[chroma_plane.index()];
            let template_plane = TemplatePlane::Chroma(chroma_plane);
            (&plane_entry.ar_coeffs, &plane_entry.points, template_plane)
        },
    };

    let sigma_template = seed_sigma(
        coeffs,
        entry.ar_shift,
        entry.grain_scale_shift,
        template_plane,
        entry.seed,
    );
    let scale = (1u32 << entry.scaling_shift) as f64;
    let step = sigma_template / (255.0 * scale);

    points
        .iter()
        .map(|&(_, value)| (value as f64 * step, 0.5 * step))
        .collect()
}

/// Whether two entries' points decode to the same strength, within their rounding.
fn same_strength(first: &FittedEntry, second: &FittedEntry, plane: Option<ChromaPlane>) -> bool {
    let first_stds = decoded_stds(first, plane);
    let second_stds = decoded_stds(second, plane);
    if first_stds.len() != second_stds.len() {
        return false;
    }

    first_stds
        .iter()
        .zip(&second_stds)
        .all(|(&(first_std, first_half), &(second_std, second_half))| {
            let gap = (first_std - second_std).abs();
            gap <= first_half + second_half + 1e-12
        })
}

/// Each luma point's scaling value over two to the scaling shift.
fn effective_points(entry: &FittedEntry) -> Vec<f64> {
    let scale = (1u32 << entry.scaling_shift) as f64;

    entry
        .points
        .iter()
        .map(|&(_, value)| value as f64 / scale)
        .collect()
}

/// The position of the left neighbour's weight.
fn left_lane() -> usize {
    AR_OFFSETS
        .iter()
        .position(|&offset| offset == (0, -1))
        .expect("left offset")
}

/// The autocovariance record of a lag-3 AR field with only a left weight of `weight`.
fn left_record(weight: f64) -> Vec<f64> {
    let left = left_lane();
    let mut weights = [0.0f64; AR_COEFFS];
    weights[left] = weight;
    let field = ar_field(&weights, 300, 300, 5);

    autocov_of(&field, 300, 300)
}

/// A chunk whose sigma sits at 2 codes with `record` as its texture.
fn chunk_with_record(record: &[f64]) -> GrainChunk {
    let edges = bucket_edges();
    let sigma = 2.0 / 255.0;
    let bucket = bucket_of(sigma, &edges);
    let mut chunk = table_chunk();
    set_luma_sigma(&mut chunk, sigma, [sigma; CURVE_KNOTS]);
    add_group_record(&mut chunk, bucket / BUCKETS_PER_GROUP, record);

    chunk
}

fn scene_of(first_frame: u64, chunks: Vec<GrainChunk>) -> SceneGrain {
    SceneGrain {
        first_frame,
        chunks,
        chroma_chunks: Vec::new(),
    }
}

/// The record of noise box-blurred over 9x9 pixels and scaled by `gain`, correlated past lag 3.
fn coarse_record(gain: f64) -> Vec<f64> {
    let size = 300;
    let radius = 4;
    let padded = size + 2 * radius;
    let noise = gaussian_field(padded, padded, 9);
    let window = ((2 * radius + 1) * (2 * radius + 1)) as f64;
    let mut field = vec![0.0f64; size * size];

    for y in 0..size {
        for x in 0..size {
            let mut total = 0.0;
            for window_y in y..=y + 2 * radius {
                let row = &noise[window_y * padded + x..window_y * padded + x + 2 * radius + 1];
                total += row.iter().sum::<f64>();
            }

            field[y * size + x] = gain * total / window;
        }
    }

    autocov_of(&field, size, size)
}

/// A chunk at [EDGE_BUCKET] and the strength group holding twice its sigma.
fn edge_chunk() -> (GrainChunk, usize) {
    let edges = bucket_edges();
    let sigma = (edges[EDGE_BUCKET] * edges[EDGE_BUCKET + 1]).sqrt();
    let mut chunk = table_chunk();
    set_luma_sigma(&mut chunk, sigma, [sigma; CURVE_KNOTS]);
    let band_high = 2.0 * sigma;
    let edge_bucket = bucket_of(band_high, &edges);

    assert_eq!(edge_bucket % BUCKETS_PER_GROUP, 0);

    (chunk, edge_bucket / BUCKETS_PER_GROUP)
}

#[test]
fn steady_scene_is_one_segment() {
    let first = chunk_at(2.0, 300, None);
    let second = chunk_at(2.05, 300, None);
    let third = chunk_at(1.98, 300, None);
    let chunks = vec![first, second, third];
    let scene = scene_of(100, chunks);

    let segments = segment_scene(&scene);

    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].first_frame, 100);
    assert_eq!(segments[0].last_frame, 100 + 3 * CHUNK_FRAMES as u64 - 1);
}

#[test]
fn drift_splits_on_a_chunk_boundary() {
    let first = chunk_at(2.0, 300, None);
    let second = chunk_at(2.0, 300, None);
    let drifted = chunk_at(2.8, 300, None);
    let chunks = vec![first, second, drifted];
    let scene = scene_of(0, chunks);

    let segments = segment_scene(&scene);

    assert_eq!(segments.len(), 2);
    assert_eq!(segments[1].first_frame, 2 * CHUNK_FRAMES as u64);
}

#[test]
fn a_thin_chunk_joins_the_open_segment() {
    let full = chunk_at(2.0, 300, None);
    let thin = table_chunk();
    let chunks = vec![full, thin];
    let scene = scene_of(0, chunks);

    let segments = segment_scene(&scene);

    assert_eq!(segments.len(), 1);
}

#[test]
fn a_fitted_entry_has_points_and_weights() {
    let chunk = chunk_at(2.0, 300, None);
    let scene = scene_of(0, vec![chunk]);
    let scenes = vec![scene];

    let entries = fit_measured(&scenes);
    let lumas: Vec<u8> = entries[0].points.iter().map(|&(luma, _)| luma).collect();

    assert_eq!(entries.len(), CHUNK_FRAMES as usize);
    assert_eq!(lumas, CURVE_LUMA_KNOTS);
    assert!(entries[0].ar_coeffs.iter().any(|&coeff| coeff != 0));
}

#[test]
fn a_thin_chunk_never_gets_its_own_entry() {
    let first_chunk = chunk_at(1.0, 300, None);
    let before_thin = chunk_at(3.0, 300, Some(3.0));
    let thin = table_chunk();
    let after_thin = chunk_at(3.0, 300, Some(4.0));
    let second_chunks = vec![before_thin, thin, after_thin];
    let first_scene = scene_of(0, vec![first_chunk]);
    let second_scene = scene_of(24, second_chunks);
    let scenes = vec![first_scene, second_scene];

    let entries = fit_measured(&scenes);
    let first = entry_at(&entries, 0);
    let before = entry_at(&entries, 24);
    let after = entry_at(&entries, 24 + 2 * CHUNK_FRAMES as u64);
    let last = entries.last().expect("entries");

    assert_eq!(entries.len(), 4 * CHUNK_FRAMES as usize);
    assert_eq!(last.last_frame, 24 + 3 * CHUNK_FRAMES as u64 - 1);
    assert!(same_strength(before, after, None));
    assert!(!same_strength(first, before, None));
}

#[test]
fn missing_texture_borrows_from_the_nearest_segment() {
    let mut no_texture = chunk_at(2.0, 300, None);
    clear_pixels(&mut no_texture);
    let textured = chunk_at(2.0, 300, None);
    let first_scene = scene_of(0, vec![textured]);
    let second_scene = scene_of(24, vec![no_texture]);
    let scenes = vec![first_scene, second_scene];

    let entries = fit_measured(&scenes);
    let borrower = entry_at(&entries, 24);

    assert_eq!(entries.len(), 2 * CHUNK_FRAMES as usize);
    assert_eq!(borrower.ar_coeffs, entries[0].ar_coeffs);
}

#[test]
fn sparse_scene_borrows_from_a_neighbouring_scene() {
    let dense = chunk_at(2.0, 300, None);
    let sparse = table_chunk();
    let first_scene = scene_of(0, vec![dense]);
    let second_scene = scene_of(24, vec![sparse]);
    let scenes = vec![first_scene, second_scene];

    let entries = fit_measured(&scenes);
    let borrower = entry_at(&entries, 24);

    assert_eq!(entries.len(), 2 * CHUNK_FRAMES as usize);
    assert!(same_strength(borrower, &entries[0], None));
}

#[test]
fn sparse_segment_with_no_donor_gets_no_entry() {
    let sparse = table_chunk();
    let scene = scene_of(0, vec![sparse]);
    let scenes = vec![scene];

    let entries = fit_measured(&scenes);

    assert!(entries.is_empty());
}

#[test]
fn an_outlier_group_leaves_the_texture_unchanged() {
    let edges = bucket_edges();
    let grain_only = chunk_at(2.0, 300, None);
    let grain_group = bucket_of(2.0 / 255.0, &edges) / BUCKETS_PER_GROUP;
    let outlier_bucket = bucket_of(8.0 / 255.0, &edges);
    let coarse = coarse_record(40.0);

    let mut with_outlier = grain_only.clone();
    add_group_record(&mut with_outlier, outlier_bucket / BUCKETS_PER_GROUP, &coarse);

    let mut mixed = grain_only.clone();
    add_group_record(&mut mixed, grain_group, &coarse);

    let clean_scene = scene_of(0, vec![grain_only]);
    let outlier_scene = scene_of(0, vec![with_outlier]);
    let mixed_scene = scene_of(0, vec![mixed]);
    let clean_entries = fit_measured(&[clean_scene]);
    let outlier_entries = fit_measured(&[outlier_scene]);
    let mixed_entries = fit_measured(&[mixed_scene]);
    let grain = grain_record();

    assert!(coarse[0] > 10.0 * grain[0]);
    assert!(clean_entries[0].ar_coeffs.iter().any(|&coeff| coeff != 0));
    assert_eq!(outlier_entries[0].ar_coeffs, clean_entries[0].ar_coeffs);
    assert_ne!(mixed_entries[0].ar_coeffs, clean_entries[0].ar_coeffs);
}

#[test]
fn a_group_overlapping_the_band_edge_gives_the_texture() {
    let (mut chunk, edge_group) = edge_chunk();
    let record = grain_record();
    add_group_record(&mut chunk, edge_group, &record);

    let scene = scene_of(0, vec![chunk]);
    let entries = fit_measured(&[scene]);

    assert_eq!(entries.len(), CHUNK_FRAMES as usize);
    assert!(entries[0].ar_coeffs.iter().any(|&coeff| coeff != 0));
}

#[test]
fn a_group_past_the_band_is_excluded_from_the_pooled_texture() {
    use crate::grain::consts::LAG_COUNT;

    let (mut chunk, edge_group) = edge_chunk();
    let base_record = grain_record();
    let mut outlier_record = vec![0.0f64; LAG_COUNT + 1];
    outlier_record[0] = 1_000_000.0;
    outlier_record[1] = 0.0;
    outlier_record[LAG_COUNT] = 20_000.0;

    let anchor_group = bucket_of(2.0 / 255.0, &bucket_edges()) / BUCKETS_PER_GROUP;
    add_group_record(&mut chunk, anchor_group, &base_record);
    let mut chunk_with_outlier = chunk.clone();
    add_group_record(&mut chunk_with_outlier, edge_group + 1, &outlier_record);

    let clean_entries = fit_measured(&[scene_of(0, vec![chunk])]);
    let outlier_entries = fit_measured(&[scene_of(0, vec![chunk_with_outlier])]);

    assert!(!clean_entries.is_empty());
    assert_eq!(clean_entries[0].ar_coeffs, outlier_entries[0].ar_coeffs);
}

#[test]
fn a_segment_without_chroma_borrows_from_its_neighbour() {
    let steady = chunk_at(2.0, 300, None);
    let drifted = chunk_at(2.8, 300, None);
    let settled = chunk_at(2.0, 300, None);
    let thin_chroma = table_chunk();
    let steady_chroma = chroma_chunk(&steady, &steady);
    let drifted_chroma = chroma_chunk(&thin_chroma, &thin_chroma);
    let settled_chroma = chroma_chunk(&settled, &settled);
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![steady, drifted, settled],
        chroma_chunks: vec![steady_chroma, drifted_chroma, settled_chroma],
    };

    let entries = fit_with_chroma(&[scene]);
    let steady_entry = &entries[0];
    let drifted_entry = entry_at(&entries, CHUNK_FRAMES as u64);
    let steady_planes = steady_entry.chroma.as_ref().expect("both chroma planes");
    let drifted_planes = drifted_entry.chroma.as_ref().expect("both chroma planes");

    assert_eq!(entries.len(), 3 * CHUNK_FRAMES as usize);
    assert_eq!(drifted_entry.ar_shift, steady_entry.ar_shift);
    for plane in [ChromaPlane::Cb, ChromaPlane::Cr] {
        let slot = plane.index();
        assert_eq!(drifted_planes[slot].ar_coeffs, steady_planes[slot].ar_coeffs);
        assert!(
            same_strength(drifted_entry, steady_entry, Some(plane)),
            "{plane:?}"
        );
    }
}

#[test]
fn the_ar_shift_fits_every_plane() {
    let luma_record = left_record(0.15);
    let chroma_record = left_record(0.7);
    let luma = chunk_with_record(&luma_record);
    let chroma_tables = chunk_with_record(&chroma_record);
    let chroma = chroma_chunk(&chroma_tables, &chroma_tables);
    let scenes = vec![SceneGrain {
        first_frame: 0,
        chunks: vec![luma],
        chroma_chunks: vec![chroma],
    }];

    let luma_only = fit_measured(&scenes);
    let with_chroma = fit_with_chroma(&scenes);
    let entry = &with_chroma[0];
    let planes = entry.chroma.as_ref().expect("both chroma planes");
    let left = left_lane();
    let luma_only_left = luma_only[0].ar_coeffs[left];
    let shared_left = entry.ar_coeffs[left];

    assert_eq!(luma_only[0].ar_shift, 9);
    assert_eq!(entry.ar_shift, 7);
    assert!(
        (4 * shared_left - luma_only_left).abs() <= 2,
        "{shared_left} {luma_only_left}"
    );
    for plane in planes {
        let chroma_left = plane.ar_coeffs[left];
        assert!((64..127).contains(&chroma_left), "{chroma_left}");
    }
}

#[test]
fn strong_chroma_lowers_the_scaling_shift() {
    let luma = chunk_at(2.0, 300, None);
    let chroma_tables = chunk_at(2.0, 300, Some(8.0));
    let chroma = chroma_chunk(&chroma_tables, &chroma_tables);
    let scenes = vec![SceneGrain {
        first_frame: 0,
        chunks: vec![luma],
        chroma_chunks: vec![chroma],
    }];

    let luma_only = fit_measured(&scenes);
    let with_chroma = fit_with_chroma(&scenes);
    let entry = &with_chroma[0];
    let planes = entry.chroma.as_ref().expect("both chroma planes");

    assert!(entry.scaling_shift < luma_only[0].scaling_shift);
    for plane in planes {
        let capped = plane.points.iter().any(|&(_, value)| value == 255);
        assert!(!capped || entry.scaling_shift == 8, "{:?}", plane.points);
    }
}

#[test]
fn strength_reads_the_five_knot_curve() {
    let weak_chunk = chunk_at(1.0, 300, Some(2.0));
    let strong_chunk = chunk_at(1.0, 300, Some(4.0));

    let weak = fit_chunk(weak_chunk);
    let strong = fit_chunk(strong_chunk);
    let weak_points = effective_points(&weak);
    let strong_points = effective_points(&strong);
    let coarsest_shift = weak.scaling_shift.min(strong.scaling_shift);
    let step = 1.0 / (1u32 << coarsest_shift) as f64;

    assert_eq!(weak.ar_coeffs, strong.ar_coeffs);
    assert_eq!(weak_points.len(), CURVE_KNOTS);
    assert_eq!(weak_points.len(), strong_points.len());
    for (&weak_point, &strong_point) in weak_points.iter().zip(&strong_points) {
        let error = (strong_point - 2.0 * weak_point).abs();
        assert!(error <= step, "{weak_point} {strong_point}");
    }
}

#[test]
fn frame_sigma_does_not_override_curve_strength() {
    let low_source = chunk_at(1.0, 300, Some(2.0));
    let high_source = chunk_at(1.5, 300, Some(2.0));

    let low = fit_chunk(low_source);
    let high = fit_chunk(high_source);

    assert_eq!(low.ar_coeffs, high.ar_coeffs);
    assert_eq!(low.scaling_shift, high.scaling_shift);
    assert_eq!(low.points, high.points);
}

#[test]
fn faint_grain_gives_finite_small_points() {
    let chunk = chunk_at(1.0, 300, Some(0.2));
    let entry = fit_chunk(chunk);
    let points = effective_points(&entry);

    assert_eq!(points.len(), CURVE_KNOTS);
    for point in points {
        assert!(point.is_finite() && point > 0.0, "{point}");
    }
}

#[test]
fn pooled_record_anchors_to_table_histogram_ignoring_spiked_scene_sigma() {
    use crate::grain::chunk::TableSums;
    use crate::grain::consts::{BUCKETS_PER_GROUP, LAG_COUNT};
    use crate::grain::fit::bucket_edges;
    use crate::grain::segment::{anchor_std_of, pooled_record};

    let edges = bucket_edges();
    let mut stats = TableSums::zeroed();
    let clean_group = 6usize;
    let spike_group = 14usize;

    // 100k clean pixels in group 6 with lag-0 = 1.0, lag-1 = 0.6; 15k spike outliers in group 14.
    stats.pixels[clean_group] = 100_000.0;
    stats.autocov[clean_group * LAG_COUNT] = 100_000.0;
    stats.autocov[clean_group * LAG_COUNT + 1] = 60_000.0;

    stats.pixels[spike_group] = 15_000.0;
    stats.autocov[spike_group * LAG_COUNT] = 15_000.0 * 100.0;
    stats.autocov[spike_group * LAG_COUNT + 1] = 0.0;

    let anchor = anchor_std_of(&stats, &edges).expect("anchor std");
    let g6_lo = f64::from(edges[clean_group * BUCKETS_PER_GROUP]);
    let g6_hi = f64::from(edges[(clean_group + 1) * BUCKETS_PER_GROUP]);
    assert!(
        anchor >= g6_lo && anchor <= g6_hi,
        "anchor {anchor} outside group 6 ({g6_lo}..={g6_hi})"
    );

    let pooled = pooled_record(&stats, &edges).expect("pooled record");
    assert_eq!(pooled[LAG_COUNT], 100_000.0, "spike group 14 must be excluded");
    assert!((pooled[1] / pooled[0] - 0.6).abs() < 1.0e-12);

    // Spiking SceneGrain frame_sigma 10x does not perturb AR coefficients at all.
    let normal_chunk = chunk_at(1.5, 300, Some(1.5));
    let spiked_chunk = chunk_at(15.0, 300, Some(1.5));
    let normal_entry = fit_chunk(normal_chunk);
    let spiked_entry = fit_chunk(spiked_chunk);
    assert_eq!(normal_entry.ar_coeffs, spiked_entry.ar_coeffs);
}

#[test]
fn anchor_std_of_interpolates_across_adjacent_straddling_groups() {
    use crate::grain::chunk::TableSums;
    use crate::grain::consts::{BUCKETS_PER_GROUP, LAG_COUNT};
    use crate::grain::fit::bucket_edges;
    use crate::grain::segment::{anchor_std_of, pooled_record};

    let edges = bucket_edges();
    let mut stats = TableSums::zeroed();
    stats.pixels[8] = 50_000.0;
    stats.autocov[8 * LAG_COUNT] = 50_000.0;
    stats.pixels[9] = 50_000.0;
    stats.autocov[9 * LAG_COUNT] = 50_000.0;

    let anchor = anchor_std_of(&stats, &edges).expect("straddling anchor");
    let boundary = f64::from(edges[9 * BUCKETS_PER_GROUP]);
    assert!(
        (anchor - boundary).abs() / boundary < 0.01,
        "anchor {anchor} not within 1% of boundary {boundary}"
    );

    let pooled = pooled_record(&stats, &edges).expect("pooled straddling groups");
    assert_eq!(pooled[LAG_COUNT], 100_000.0);
}

#[test]
fn pan_burst_low_calm_chunk_does_not_split_segment_or_shift_curve() {
    use crate::grain::segment::segment_scene;

    let mut c0 = chunk_at(2.0, 300, Some(2.0));
    c0.frame_calm = vec![1.0_f32; c0.frames as usize];

    let mut c1 = chunk_at(10.0, 300, Some(10.0));
    c1.frame_calm = vec![0.1_f32; c1.frames as usize];

    let mut c2 = chunk_at(2.0, 300, Some(2.0));
    c2.frame_calm = vec![1.0_f32; c2.frames as usize];

    let scene = scene_of(0, vec![c0, c1, c2]);
    let segments = segment_scene(&scene);
    assert_eq!(
        segments.len(),
        1,
        "low-calm pan burst chunk must not split the scene into multiple segments"
    );

    let entries = fit_measured(&[scene]);
    let baseline_scene = scene_of(0, vec![chunk_at(2.0, 300, Some(2.0))]);
    let baseline = fit_measured(&[baseline_scene]);
    assert!(
        same_strength(&entries[0], &baseline[0], None),
        "weighted median should keep curve anchored to calm chunks"
    );
}

#[test]
fn removed_grain_ceiling_caps_inflated_curve_when_sufficient_smooth_pixels() {
    use crate::grain::chunk::RemovedSums;
    use crate::grain::consts::{CURVE_KNOTS, REMOVED_BINS, REMOVED_CEILING_KAPPA};
    use crate::grain::segment::apply_removed_ceiling_luma;

    let inflated = [8.0 / 255.0; CURVE_KNOTS];
    let removed_sigma = 3.0 / 255.0;
    let count_per_bin = 10_000.0;
    let mut removed = RemovedSums::zeroed();
    for bin in 0..REMOVED_BINS {
        removed.count[bin] = count_per_bin;
        removed.sum[bin] = 0.0;
        removed.sum_sq[bin] = (count_per_bin - 1.0) * removed_sigma * removed_sigma;
    }

    let capped = apply_removed_ceiling_luma(inflated, &removed);
    let expected_cap = REMOVED_CEILING_KAPPA * removed_sigma;
    for (knot, &value) in capped.iter().enumerate() {
        assert!(
            (value - expected_cap).abs() < 1.0e-6,
            "knot {knot} should be capped to {expected_cap:.6}, got {value:.6}"
        );
    }
}

#[test]
fn removed_grain_ceiling_skips_sparse_knots_below_pixel_floor() {
    use crate::grain::chunk::RemovedSums;
    use crate::grain::consts::{CURVE_KNOTS, REMOVED_BINS};
    use crate::grain::segment::apply_removed_ceiling_luma;

    let inflated = [8.0 / 255.0; CURVE_KNOTS];
    let removed_sigma = 2.0 / 255.0;
    let mut removed = RemovedSums::zeroed();
    // Populate only 500 pixels per bin (below MIN_REMOVED_BIN_PIXELS = 1024).
    for bin in 0..REMOVED_BINS {
        removed.count[bin] = 500.0;
        removed.sum[bin] = 0.0;
        removed.sum_sq[bin] = 499.0 * removed_sigma * removed_sigma;
    }

    let result = apply_removed_ceiling_luma(inflated, &removed);
    assert_eq!(
        result, inflated,
        "sparse knots below pixel floor must remain untouched"
    );
}

#[test]
fn frozen_run_prefers_spatial_ar_over_empty_or_sparse_temporal_ar() {
    use crate::grain::modes::{GrainMode, GrainRun};
    use crate::grain::segment::fit_scenes;

    let mut chunk = chunk_at(2.0, 300, Some(2.0));
    // Move the populated temporal table into `frame_spatial_tables` and clear temporal `frame_tables`.
    chunk.frame_spatial_tables = chunk.frame_tables.clone();
    clear_pixels(&mut chunk);

    let frames = u64::from(chunk.frames);
    let scene = scene_of(0, vec![chunk]);
    let runs = [GrainRun {
        first_frame: 0,
        last_frame: frames - 1,
        mode: GrainMode::Frozen,
    }];
    let options = FitOptions::default();
    let entries = fit_scenes(&[&scene], &options, &runs);

    assert_eq!(entries.len(), 1, "frozen run produces one entry");
    assert!(
        entries[0].ar_coeffs.iter().any(|&coeff| coeff != 0),
        "frozen run must solve non-zero AR coefficients from spatial table when temporal table is empty"
    );
}

#[test]
fn legacy_v2_0_chunks_without_calm_removed_or_spatial_behave_cleanly() {
    let chunk = chunk_at(2.5, 300, Some(2.5));
    assert!(chunk.frame_calm.is_empty());
    assert!(chunk.frame_removed.is_empty());
    assert!(chunk.frame_spatial_tables.is_empty());

    let scene = scene_of(0, vec![chunk]);
    let entries = fit_measured(&[scene]);
    assert!(!entries.is_empty());
    assert!(entries[0].ar_coeffs.iter().any(|&coeff| coeff != 0));
}

#[test]
fn single_active_chroma_plane_does_not_zero_sibling() {
    let luma = chunk_at(4.0, 300, Some(4.0));
    let cb = chunk_at(6.0, 300, Some(6.0));
    let cr = table_chunk();
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![luma],
        chroma_chunks: vec![chroma_chunk(&cb, &cr)],
    };

    let entries = fit_with_chroma(&[scene]);
    assert_eq!(entries.len(), CHUNK_FRAMES as usize);
    let [cb_entry, cr_entry] = entries[0]
        .chroma
        .as_ref()
        .expect("single active chroma plane must still emit chroma");
    assert!(
        cb_entry.points.iter().any(|&(_, val)| val > 0),
        "active Cb must keep non-zero scaling"
    );
    assert_eq!(cr_entry.points, [(0, 0), (255, 0)], "absent Cr must be zeroed");
    assert_eq!(
        cr_entry.ar_coeffs, [0; AR_COEFFS],
        "absent Cr must have zero AR coeffs"
    );
}

#[test]
fn starved_ar_falls_back_to_white_ar_preserving_measured_sigma() {
    let mut luma = chunk_at(8.0, 300, Some(8.0));
    clear_pixels(&mut luma);
    let mut cb = chunk_at(8.0, 300, Some(8.0));
    clear_pixels(&mut cb);
    let mut cr = chunk_at(8.0, 300, Some(8.0));
    clear_pixels(&mut cr);

    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![luma],
        chroma_chunks: vec![chroma_chunk(&cb, &cr)],
    };

    let entries = fit_with_chroma(&[scene]);
    assert_eq!(
        entries.len(),
        CHUNK_FRAMES as usize,
        "starved AR must still emit entries via white-AR fallback"
    );
    assert_eq!(entries[0].ar_coeffs, [0; AR_COEFFS]);
    assert!(
        entries[0].points.iter().any(|&(_, val)| val > 0),
        "luma white-AR fallback must preserve measured sigma"
    );
    let [cb_entry, cr_entry] = entries[0].chroma.as_ref().expect("chroma must be emitted");
    assert_eq!(cb_entry.ar_coeffs, [0; AR_COEFFS]);
    assert_eq!(cr_entry.ar_coeffs, [0; AR_COEFFS]);
    assert!(cb_entry.points.iter().any(|&(_, val)| val > 0));
    assert!(cr_entry.points.iter().any(|&(_, val)| val > 0));
}

#[test]
fn chroma_only_scene_emits_zeroed_luma_and_active_chroma() {
    let luma = table_chunk();
    let cb = chunk_at(12.0, 300, Some(12.0));
    let cr = chunk_at(6.0, 300, Some(6.0));
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![luma],
        chroma_chunks: vec![chroma_chunk(&cb, &cr)],
    };

    let entries = fit_with_chroma(&[scene]);
    assert_eq!(
        entries.len(),
        CHUNK_FRAMES as usize,
        "chroma-only scene must emit entries"
    );
    assert_eq!(entries[0].points, [(0, 0), (255, 0)]);
    assert_eq!(entries[0].ar_coeffs, [0; AR_COEFFS]);
    let [cb_entry, cr_entry] = entries[0].chroma.as_ref().expect("chroma must be active");
    assert!(cb_entry.points.iter().any(|&(_, val)| val > 0));
    assert!(cr_entry.points.iter().any(|&(_, val)| val > 0));
}
