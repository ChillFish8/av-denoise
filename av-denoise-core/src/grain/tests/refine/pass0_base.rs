use super::diff::{ar1_weights, pack_single_frame_table, synthetic_spat16_record_with_rho};
use super::{
    FastMockScorer,
    entry_eff_luma,
    lags_from_spectrum,
    mock_diff_measure_unit,
    synthetic_chroma_chunk,
    synthetic_luma_chunk,
    uniform_histogram,
    white_lags,
};
use crate::grain::chunk::GrainChunk;
use crate::grain::consts::{
    AR_COEFFS,
    CHROMA_PLANES,
    CURVE_KNOTS,
    FRAME_REMOVED_LEN,
    LUMA_SIGMA_LEN,
    REMOVED_BIN_WORDS,
    REMOVED_BINS,
};
use crate::grain::fit::{ar_spectrum, bucket_edges};
use crate::grain::modes::StaticGrain;
use crate::grain::refine::{ClosedLoopFitter, RefineOptions, UnitMeasurement};
use crate::grain::seeds::SeedSigmas;
use crate::grain::segment::SceneGrain;
use crate::grain::table::FitOptions;
use crate::grain::tests::synthetic::{ar_field, cell_mean_removed_record};

fn pack_removed_frame(bin_stds_codes: &[f64; REMOVED_BINS]) -> Vec<f32> {
    let mut frame = vec![0.0_f32; FRAME_REMOVED_LEN];
    let count = 8_000.0_f64;
    for (bin, &sigma_codes) in bin_stds_codes.iter().enumerate() {
        if sigma_codes > 0.0 {
            let sigma = sigma_codes / 255.0;
            let base = bin * REMOVED_BIN_WORDS;
            frame[base] = count as f32;
            frame[base + 2] = ((count - 1.0) * sigma * sigma) as f32;
        }
    }

    frame
}

fn assert_pass1_converges(
    fitter: &mut ClosedLoopFitter,
    scorer: &mut FastMockScorer,
    sigmas: &mut SeedSigmas,
    label: &str,
) {
    let entries = fitter.current_entries();
    let active = fitter.active_windows();
    let meas = mock_diff_measure_unit(
        active[0].unit_id,
        active[0].window_first,
        &entries,
        1.0,
        None,
        1.0,
        sigmas,
    );
    let summary1 = fitter
        .apply_diff_pass_measurements(1, &[meas], scorer)
        .expect("pass 1");
    assert!(
        summary1.converged_units == 1 && summary1.max_error < 0.05,
        "{label}: Pass 1 must converge cleanly, got converged={} max_error={:.4}",
        summary1.converged_units,
        summary1.max_error
    );
}

#[test]
fn pass0_clean_fg0_phantom_curve_is_zeroed_by_removed_ceiling_and_temp_floor() {
    let edges = bucket_edges();
    let options = FitOptions::default().with_static_grain(StaticGrain::Off);
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 24,
        tolerance: 0.05,
    };
    let target = [
        0.30 / 255.0,
        1.59 / 255.0,
        2.64 / 255.0,
        2.69 / 255.0,
        2.69 / 255.0,
    ];
    let phantom = [
        1.70 / 255.0,
        0.89 / 255.0,
        0.25 / 255.0,
        0.10 / 255.0,
        0.10 / 255.0,
    ];
    let clean_temp_field = ar_field(&ar1_weights(0.65), 320, 320, 931);
    let clean_temp_rec = cell_mean_removed_record(&clean_temp_field, 320, 320);

    // Subcases A (with removed_grain) and B (empty removed_grain + smooth-gradient SPAT).
    for with_removed in [true, false] {
        let scene = SceneGrain {
            first_frame: 0,
            chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
            chroma_chunks: Vec::new(),
        };
        let mut scorer = FastMockScorer;
        let mut sigmas = SeedSigmas::new();
        let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter");
        let mut frame_sigma = vec![phantom[0] as f32];
        frame_sigma.extend(phantom.map(|val| val as f32));

        let (frame_removed, frame_spatial_tables) = if with_removed {
            let mut bins = [0.0_f64; REMOVED_BINS];
            bins[0..3].fill(0.26 / 1.35);
            bins[3..6].fill(0.42 / 1.35);
            bins[6..10].fill(0.22 / 1.35);
            (pack_removed_frame(&bins), Vec::new())
        } else {
            let smooth_spat = synthetic_spat16_record_with_rho(0.91, 0.50 / 255.0, 100_000.0);
            (
                Vec::new(),
                pack_single_frame_table(0.50 / 255.0, &smooth_spat, &edges),
            )
        };

        let base_chunk = GrainChunk {
            frames: 1,
            frame_tables: pack_single_frame_table(0.12 / 255.0, &clean_temp_rec, &edges),
            frame_spatial_tables,
            frame_sigma,
            frame_removed,
            ..GrainChunk::empty()
        };
        let summary0 = fitter.apply_base_measurements(&[UnitMeasurement {
            unit_id: 0,
            luma_chunks: vec![base_chunk],
            chroma_chunks: Vec::new(),
            luma_histogram: uniform_histogram(),
        }]);
        assert_eq!(summary0.converged_units, 0);

        let pass0_eff = entry_eff_luma(&fitter.current_entries()[0], &mut sigmas);
        assert!(
            pass0_eff[0] >= 0.25 / 255.0 && pass0_eff[1] >= 1.50 / 255.0,
            "with_removed={with_removed}: phantom Pass-0 base must not zero k0 or shrink k1, got k0={:.4}c k1={:.4}c",
            pass0_eff[0] * 255.0,
            pass0_eff[1] * 255.0
        );
        assert_pass1_converges(&mut fitter, &mut scorer, &mut sigmas, "subcase A/B");
    }

    // Subcase C: above-floor white TEMP with removed_ceiling zeroing all knots must also zero base_autocov.
    let coarse_lags = lags_from_spectrum(&ar_spectrum(&ar1_weights(0.55)));
    let scene_c = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(
            24,
            [2.0 / 255.0; CURVE_KNOTS],
            &[5_000.0; 24],
            &coarse_lags,
        )],
        chroma_chunks: Vec::new(),
    };
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene_c], &options, &refine, &mut scorer).expect("fitter c");
    let before = entry_eff_luma(&fitter.current_entries()[0], &mut sigmas);

    let mut base_chunk_c = synthetic_luma_chunk(1, [0.60 / 255.0; CURVE_KNOTS], &[100_000.0], &white_lags());
    base_chunk_c.frame_removed = pack_removed_frame(&[0.15; REMOVED_BINS]);
    fitter.apply_base_measurements(&[UnitMeasurement {
        unit_id: 0,
        luma_chunks: vec![base_chunk_c],
        chroma_chunks: Vec::new(),
        luma_histogram: uniform_histogram(),
    }]);
    assert_eq!(
        entry_eff_luma(&fitter.current_entries()[0], &mut sigmas),
        before,
        "removed_ceiling zeroing all knots must leave cmd untouched"
    );
    assert_pass1_converges(&mut fitter, &mut scorer, &mut sigmas, "subcase C");
}

#[test]
fn pass0_mild_frozen_base_grain_is_rescued_by_spat_despite_low_removed_grain() {
    let edges = bucket_edges();
    let refine = RefineOptions {
        max_passes: 3,
        window_frames: 24,
        tolerance: 0.05,
    };
    let target = [2.0 / 255.0; CURVE_KNOTS];
    let scene = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: Vec::new(),
    };
    let options = FitOptions::default().with_static_grain(StaticGrain::Off);
    let mut scorer = FastMockScorer;
    let mut sigmas = SeedSigmas::new();
    let mut fitter = ClosedLoopFitter::new(&[scene], &options, &refine, &mut scorer).expect("fitter");

    let sub_temp = ar_field(&[0.0; AR_COEFFS], 320, 320, 941);
    let sub_temp_rec = cell_mean_removed_record(&sub_temp, 320, 320);
    let frozen_spat_rec = synthetic_spat16_record_with_rho(0.20, 0.65 / 255.0, 100_000.0);
    let base_chunk = GrainChunk {
        frames: 1,
        frame_tables: pack_single_frame_table(0.15 / 255.0, &sub_temp_rec, &edges),
        frame_spatial_tables: pack_single_frame_table(0.65 / 255.0, &frozen_spat_rec, &edges),
        frame_sigma: vec![(0.65 / 255.0) as f32; LUMA_SIGMA_LEN],
        frame_removed: pack_removed_frame(&[0.10; REMOVED_BINS]),
        ..GrainChunk::empty()
    };
    fitter.apply_base_measurements(&[UnitMeasurement {
        unit_id: 0,
        luma_chunks: vec![base_chunk],
        chroma_chunks: Vec::new(),
        luma_histogram: uniform_histogram(),
    }]);

    let expected_deficit = (2.0_f64.powi(2) - 0.65_f64.powi(2)).sqrt() / 255.0;
    let pass0_eff = entry_eff_luma(&fitter.current_entries()[0], &mut sigmas);
    assert!(
        pass0_eff[2] < 1.94 / 255.0 && (pass0_eff[2] - expected_deficit).abs() / expected_deficit < 0.05,
        "mild frozen SPAT base must be rescued without removed ceiling crushing it: got {:.4}c vs {:.4}c",
        pass0_eff[2] * 255.0,
        expected_deficit * 255.0
    );

    // Chroma clean-base capping: above-floor chroma TEMP + low chroma removed_grain leaves chroma cmd untouched.
    let target_c = [1.5 / 255.0; CURVE_KNOTS];
    let scene_c = SceneGrain {
        first_frame: 0,
        chunks: vec![synthetic_luma_chunk(24, target, &[5_000.0; 24], &white_lags())],
        chroma_chunks: vec![synthetic_chroma_chunk(
            24,
            target_c,
            target_c,
            5_000.0,
            &white_lags(),
            &white_lags(),
        )],
    };
    let chroma_opts = FitOptions::default()
        .with_chroma(true)
        .with_static_grain(StaticGrain::Off);
    let mut fitter_c = ClosedLoopFitter::new(&[scene_c], &chroma_opts, &refine, &mut scorer).expect("chroma");
    let before_cb = fitter_c.current_entries()[0].chroma.as_ref().expect("cb").clone();

    let mut chroma_base = synthetic_chroma_chunk(
        1,
        [0.70 / 255.0; CURVE_KNOTS],
        [0.70 / 255.0; CURVE_KNOTS],
        100_000.0,
        &white_lags(),
        &white_lags(),
    );
    let mut chroma_removed = vec![0.0_f32; CHROMA_PLANES * FRAME_REMOVED_LEN];
    for plane in 0..CHROMA_PLANES {
        let offset = plane * FRAME_REMOVED_LEN;
        chroma_removed[offset] = 8_000.0_f32;
        chroma_removed[offset + 2] = (7_999.0_f64 * (0.15 / 255.0_f64).powi(2)) as f32;
    }
    chroma_base.frame_removed = chroma_removed;
    fitter_c.apply_base_measurements(&[UnitMeasurement {
        unit_id: 0,
        luma_chunks: vec![GrainChunk::empty()],
        chroma_chunks: vec![chroma_base],
        luma_histogram: uniform_histogram(),
    }]);
    assert_eq!(
        fitter_c.current_entries()[0].chroma.as_ref().expect("cb")[0].points,
        before_cb[0].points,
        "chroma removed_ceiling must cap phantom chroma Pass-0 base"
    );
}
