use super::synthetic::{chroma_chunk, chunk_at, set_luma_sigma, table_chunk};
use crate::grain::chroma::{ChromaFit, chroma_parts, chroma_scaling, chroma_texture_of};
use crate::grain::consts::{BUCKETS_PER_GROUP, CURVE_KNOTS};
use crate::grain::fit::{
    bucket_edges,
    bucket_of,
    finest_ar_shift,
    quantise_at,
    undo_mean_removal,
    yule_walker,
};
use crate::grain::seeds::SeedSigmas;
use crate::grain::template::{ChromaPlane, TemplatePlane, seed_sigma};

#[test]
fn chroma_texture_matches_the_luma_fit_of_the_same_sums() {
    let edges = bucket_edges();
    let median = 2.0 / 255.0;
    let chunk = chunk_at(2.0, 300, None);
    let stats = chunk.summed_table();
    let group = bucket_of(median as f32, &edges) / BUCKETS_PER_GROUP;
    let mut record = stats.group_autocov(group).to_vec();
    record.push(stats.pixels[group]);

    let corrected = undo_mean_removal(&record);
    let expected = yule_walker(&corrected).expect("a well-conditioned system");
    let texture = chroma_texture_of(&stats, median, &edges).expect("the chunk has a texture");

    assert_eq!(texture.weights, expected);
}

#[test]
fn chroma_scaling_scales_its_five_knot_curve() {
    let edges = bucket_edges();
    let median = 2.0 / 255.0;
    let chunk = chunk_at(2.0, 300, None);
    let stats = chunk.summed_table();
    let texture = chroma_texture_of(&stats, median, &edges).expect("the chunk has a texture");
    let target_sigma = 1.0 / 255.0;
    let fit = ChromaFit {
        texture,
        target: [target_sigma; CURVE_KNOTS],
    };
    let finest_shift = finest_ar_shift(&texture.weights);
    let ar_shift = 6;
    let coeffs = quantise_at(&texture.weights, ar_shift);
    let seed = 4;

    for plane in [ChromaPlane::Cb, ChromaPlane::Cr] {
        let template_plane = TemplatePlane::Chroma(plane);
        let scaling = chroma_scaling(&fit, plane, ar_shift, 0, 1.0);
        let mut sigmas = SeedSigmas::new();
        let plane_sigma = scaling.seed_sigma(seed, &mut sigmas);
        let sigma_template = seed_sigma(&coeffs, ar_shift, 0, template_plane, seed);
        let expected = target_sigma * 255.0 / sigma_template;
        let peak = scaling.peak(plane_sigma);

        assert!(finest_shift > ar_shift);
        assert_eq!(plane_sigma, sigma_template);
        assert!((peak / expected - 1.0).abs() < 1e-12, "{plane:?}");
    }
}

#[test]
fn chroma_targets_read_the_five_knot_chroma_curves() {
    let edges = bucket_edges();
    let cb_curve = [0.6 / 255.0, 0.7 / 255.0, 0.8 / 255.0, 0.9 / 255.0, 1.0 / 255.0];
    let mut cb = table_chunk();
    set_luma_sigma(&mut cb, 0.8 / 255.0, cb_curve);

    let cr = table_chunk();
    let chunk = chroma_chunk(&cb, &cr);
    let chunks = [chunk];

    let [cb_parts, cr_parts] = chroma_parts(&chunks, &edges);
    let target = cb_parts.target.expect("the Cb plane has a target");

    assert!(cr_parts.target.is_none());
    for (&got, &want) in target.iter().zip(&cb_curve) {
        assert!((got - f64::from(want)).abs() < 1e-7, "{got} vs {want}");
    }
}
