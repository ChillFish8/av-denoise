use super::coarseness_and_recovery::{
    frame_table_with_record,
    plane_detrended_record_16,
    table_sums_with_record,
};
use super::synthetic::{ar_field, autocov_of, record};
use crate::grain::chunk::{GrainChunk, TableSums};
use crate::grain::consts::{AR_COEFFS, AR_OFFSETS, CHUNK_FRAMES, CURVE_KNOTS, LAG_COUNT, LUMA_SIGMA_LEN};
use crate::grain::fit::bucket_edges;
use crate::grain::modes::StaticGrain;
use crate::grain::refine::{ClosedLoopFitter, RefineOptions};
use crate::grain::repeat::CpuSeedScorer;
use crate::grain::segment::{SceneGrain, apply_persistence_recovery, prefer_spatial_ar};
use crate::grain::table::{FitOptions, build_table_with_scorer, format_table};

fn offset_lane(dy: i32, dx: i32) -> usize {
    AR_OFFSETS
        .iter()
        .position(|&offset| offset == (dy, dx))
        .expect("a valid lag-3 AR offset")
}

fn scaled_ar_field(weights: &[f64; AR_COEFFS], sigma_codes: f64, seed: u64) -> Vec<f64> {
    let raw = ar_field(weights, 256, 256, seed);
    let mean = raw.iter().sum::<f64>() / raw.len() as f64;
    let variance = raw.iter().map(|&sample| (sample - mean).powi(2)).sum::<f64>() / raw.len() as f64;
    let scale = (sigma_codes / 255.0) / variance.sqrt();
    raw.into_iter().map(|sample| (sample - mean) * scale).collect()
}

#[test]
fn contamination_gate_rejects_non_ar1_dc_pole_for_fresh_frozen_and_persistence_recovery() {
    let edges = bucket_edges();
    let white_field = scaled_ar_field(&[0.0; AR_COEFFS], 0.70, 901);
    let white_rec = autocov_of(&white_field, 256, 256);

    let mut dc_pole = [0.0_f64; AR_COEFFS];
    dc_pole[offset_lane(0, -1)] = 0.18;
    dc_pole[offset_lane(-1, 0)] = 0.18;
    dc_pole[offset_lane(0, -2)] = 0.12;
    dc_pole[offset_lane(-2, 0)] = 0.12;
    dc_pole[offset_lane(0, -3)] = 0.08;
    dc_pole[offset_lane(-3, 0)] = 0.08;
    let contam_field = scaled_ar_field(&dc_pole, 1.40, 902);
    let contam_rec = plane_detrended_record_16(&contam_field, 256, 256);

    let temporal = table_sums_with_record(0.70 / 255.0, &white_rec, 80_000.0, &edges);
    let spatial = table_sums_with_record(1.40 / 255.0, &contam_rec, 80_000.0, &edges);

    assert!(
        !prefer_spatial_ar(&temporal, &spatial, Some(0.58), &edges),
        "non-AR(1) DC-pole SPAT must be rejected even when scalar ratio passes"
    );

    let base = 0.70 / 255.0;
    let curve = [base; CURVE_KNOTS];
    let recovered = apply_persistence_recovery(curve, base, &temporal, &spatial, Some(0.58), &edges);
    assert_eq!(
        recovered, curve,
        "contaminated SPAT must suppress persistence recovery boost"
    );

    let frames = CHUNK_FRAMES as usize;
    let persist = record(500.0, 0.58);
    let make_chunk = |temp_px: f64, spat_px: f64| -> GrainChunk {
        let temp_frame = frame_table_with_record(0.70 / 255.0, &white_rec, temp_px, &edges);
        let spat_frame = frame_table_with_record(1.40 / 255.0, &contam_rec, spat_px, &edges);
        let mut frame_sigma = Vec::with_capacity(frames * LUMA_SIGMA_LEN);
        for _ in 0..frames {
            frame_sigma.extend_from_slice(&[base as f32; LUMA_SIGMA_LEN]);
        }
        GrainChunk {
            frames: CHUNK_FRAMES,
            frame_tables: temp_frame.repeat(frames),
            frame_records: persist.repeat(frames),
            frame_sigma,
            frame_calm: vec![0.9_f32; frames],
            frame_removed: Vec::new(),
            frame_spatial_tables: spat_frame.repeat(frames),
        }
    };

    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![make_chunk(8_000.0, 2_000.0), make_chunk(2_000.0, 12_000.0)],
        chroma_chunks: Vec::new(),
    };
    let refine = RefineOptions {
        window_frames: 16,
        ..RefineOptions::default()
    };

    for static_grain in [StaticGrain::Off, StaticGrain::All] {
        let options = FitOptions {
            static_grain,
            chroma: false,
            ..FitOptions::default()
        };
        let mut scorer_open = CpuSeedScorer;
        let open = build_table_with_scorer(std::slice::from_ref(&scene), (24, 1), &options, &mut scorer_open)
            .expect("build open-loop table");

        let mut scorer_closed = CpuSeedScorer;
        let fitter = ClosedLoopFitter::new(
            std::slice::from_ref(&scene),
            &options,
            &refine,
            &mut scorer_closed,
        )
        .expect("init closed-loop fitter");
        let closed_text = format_table(&fitter.current_entries(), (24, 1));
        assert_eq!(
            closed_text, open.text,
            "Pass-0 closed-loop table must match open-loop table bit-for-bit ({static_grain:?})"
        );

        let entries = fitter.current_entries();
        let shift = entries[0].ar_shift;
        let h_weight = entries[0].ar_coeffs[offset_lane(0, -1)] as f64 / (1_u32 << shift) as f64;
        assert!(
            h_weight.abs() < 0.12,
            "contaminated SPAT must fall back to white TEMP ({static_grain:?}), got h_weight={h_weight:.4}"
        );
        assert!(
            fitter.active_windows()[0].window_first < 24,
            "SNR window must select chunk 0 via TEMP when SPAT is contaminated ({static_grain:?}), got {:?}",
            fitter.active_windows()[0]
        );
    }
}

#[test]
fn contamination_gate_preserves_dual_layer_frozen_coarse_and_clean_white_grain() {
    let edges = bucket_edges();
    let white_temp_field = scaled_ar_field(&[0.0; AR_COEFFS], 1.0, 911);
    let white_temp_rec = autocov_of(&white_temp_field, 256, 256);
    let temporal = table_sums_with_record(1.0 / 255.0, &white_temp_rec, 80_000.0, &edges);

    let base = 1.0 / 255.0;
    let curve = [base; CURVE_KNOTS];

    // Case A: dual-layer frozen ar1(0.45) + white fresh.
    let mut ar1_45 = [0.0_f64; AR_COEFFS];
    ar1_45[offset_lane(0, -1)] = 0.45;
    ar1_45[offset_lane(-1, 0)] = 0.45;
    ar1_45[offset_lane(-1, -1)] = -0.2025;
    let ar1_45_field = scaled_ar_field(&ar1_45, 1.6, 912);
    let ar1_45_rec = plane_detrended_record_16(&ar1_45_field, 256, 256);
    let spatial_a = table_sums_with_record(1.6 / 255.0, &ar1_45_rec, 80_000.0, &edges);

    assert!(
        prefer_spatial_ar(&temporal, &spatial_a, Some(0.70), &edges),
        "dual-layer frozen ar1(0.45) must keep SPAT(16x16)"
    );
    let boosted_a = apply_persistence_recovery(curve, base, &temporal, &spatial_a, Some(0.70), &edges);
    assert!(
        boosted_a[2] > 1.3 / 255.0,
        "dual-layer frozen ar1(0.45) must retain persistence recovery, got {:.4}c",
        boosted_a[2] * 255.0
    );

    // Case B: mild-correlation SPAT (peak_spat < 6.0) with high persistence.
    let mut mild_ar = [0.0_f64; AR_COEFFS];
    mild_ar[offset_lane(0, -1)] = 0.23;
    mild_ar[offset_lane(-1, 0)] = 0.23;
    mild_ar[offset_lane(-1, -1)] = -0.05;
    let mild_field = scaled_ar_field(&mild_ar, 1.8, 913);
    let mild_rec = plane_detrended_record_16(&mild_field, 256, 256);
    let spatial_b = table_sums_with_record(1.8 / 255.0, &mild_rec, 80_000.0, &edges);

    assert!(
        prefer_spatial_ar(&temporal, &spatial_b, Some(0.85), &edges),
        "mild-correlation persistent SPAT must keep SPAT(16x16)"
    );
    let boosted_b = apply_persistence_recovery(curve, base, &temporal, &spatial_b, Some(0.85), &edges);
    assert!(
        boosted_b[2] > 1.0 / 255.0,
        "mild-correlation persistent SPAT must retain persistence recovery, got {:.4}c",
        boosted_b[2] * 255.0
    );

    // Case C: clean white dual-layer.
    let white_spat_field = scaled_ar_field(&[0.0; AR_COEFFS], 1.6, 914);
    let white_spat_rec = plane_detrended_record_16(&white_spat_field, 256, 256);
    let spatial_c = table_sums_with_record(1.6 / 255.0, &white_spat_rec, 80_000.0, &edges);

    assert!(
        prefer_spatial_ar(&temporal, &spatial_c, Some(0.77), &edges),
        "clean white dual-layer must keep SPAT(16x16)"
    );
    let boosted_c = apply_persistence_recovery(curve, base, &temporal, &spatial_c, Some(0.77), &edges);
    assert!(
        boosted_c[2] > 1.3 / 255.0,
        "clean white dual-layer must retain persistence recovery, got {:.4}c",
        boosted_c[2] * 255.0
    );

    // Case D: StaticFrozen with empty TEMP and valid SPAT.
    assert!(
        prefer_spatial_ar(&TableSums::zeroed(), &spatial_a, Some(0.90), &edges),
        "StaticFrozen with empty TEMP must keep SPAT(16x16)"
    );
}

#[test]
fn contamination_gate_rejects_high_rho1_and_singular_spat_on_low_corr_temp() {
    let edges = bucket_edges();
    let white_field = scaled_ar_field(&[0.0; AR_COEFFS], 1.5, 921);
    let white_rec = autocov_of(&white_field, 256, 256);
    let temporal = table_sums_with_record(1.5 / 255.0, &white_rec, 80_000.0, &edges);

    // High-rho1 SPAT with peak_spat > MAX_SPECTRUM_PEAK_RATIO even when AR(1) excess <= 2.0.
    let mut ar1_62 = [0.0_f64; AR_COEFFS];
    ar1_62[offset_lane(0, -1)] = 0.62;
    ar1_62[offset_lane(-1, 0)] = 0.62;
    ar1_62[offset_lane(-1, -1)] = -0.3844;
    let high_rho_field = scaled_ar_field(&ar1_62, 1.6, 922);
    let high_rho_rec = plane_detrended_record_16(&high_rho_field, 256, 256);
    let spatial_high_rho = table_sums_with_record(1.6 / 255.0, &high_rho_rec, 80_000.0, &edges);

    assert!(
        !prefer_spatial_ar(&temporal, &spatial_high_rho, Some(0.50), &edges),
        "high-rho1 SPAT exceeding MAX_SPECTRUM_PEAK_RATIO on low-corr TEMP must be rejected"
    );

    // Singular constant-lag SPAT (all 46 lags equal to var * pixels so Yule-Walker fails).
    let sigma = 1.6 / 255.0;
    let pixels = 80_000.0;
    let mut singular_rec = vec![sigma * sigma * pixels; LAG_COUNT + 1];
    singular_rec[LAG_COUNT] = pixels;
    let spatial_singular = table_sums_with_record(sigma, &singular_rec, pixels, &edges);

    assert!(
        !prefer_spatial_ar(&temporal, &spatial_singular, Some(0.50), &edges),
        "singular SPAT on low-corr TEMP must be rejected without panicking"
    );
}
