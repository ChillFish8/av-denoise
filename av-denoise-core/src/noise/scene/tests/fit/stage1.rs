use super::{CELLS, FLAT_LEVEL, LOG_NOISE, LUMA_RANGE, assert_near};
use crate::noise::scene::fit::fit_scene;
use crate::noise::scene::tests::samples::{LIMITS, Noise, plain_sample};

#[test]
fn stage1_over_subtraction_does_not_explode_corrected_level_from_zero_leak_jump_cells() {
    let mut noise = Noise::new(106);
    let base_level = 0.5_f64;
    let mut samples = Vec::with_capacity(CELLS);

    for index in 0..CELLS {
        let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
        let wobble = (LOG_NOISE * noise.gaussian()).exp();
        let mut sample = plain_sample(base_level * wobble, luma);

        if index % 100 < 60 {
            // 60% calm cells with true level ~ 0.5 and mild excess lag2 so Stage 1 gamma[3] ~ 2.5
            // over-subtracts leak >= value on >50% of calm cells, collapsing unfloored stage1_flat.
            sample.lag1 = 0.4;
            sample.lag2 = 1.35;
        } else if index % 100 < 99 {
            // 39% drifting cells that drive Stage 1 gamma[3] ~ 2.5.
            let growth = noise.uniform(1.0, 6.0);
            sample.lag1 = 0.4;
            sample.lag2 = (0.96 + growth) as f32;
            sample.level = (base_level * wobble + 2.5 * growth) as f32;
        } else {
            // 1% uncompensated 2s animation jump cells with leak == 0.0 exactly.
            let jump = noise.uniform(30.0, 50.0);
            sample.level = jump as f32;
            sample.lag1 = jump as f32;
            sample.lag2 = jump as f32;
        }
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    for luma in [64.0_f32, 128.0, 192.0] {
        let predicted = fit.predict(luma, 0.0, 0.0, 0.0);
        assert!(
            predicted.is_finite()
                && f64::from(predicted) > 0.05 * base_level
                && f64::from(predicted) < 3.0 * base_level,
            "luma {luma}: Stage 1 over-subtraction must keep prediction near base_level \
             (predicted={predicted:.6}, base_level={base_level}, gamma={:?})",
            fit.gamma
        );
    }
}

#[test]
fn high_grain_stage1_over_subtraction_does_not_explode_from_zero_leak_jump_cells() {
    let mut noise = Noise::new(107);
    let scale = FLAT_LEVEL / 0.5;
    let base_level = FLAT_LEVEL;
    let mut samples = Vec::with_capacity(CELLS);

    for index in 0..CELLS {
        let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
        let wobble = (LOG_NOISE * noise.gaussian()).exp();
        let mut sample = plain_sample(base_level * wobble, luma);

        if index % 100 < 60 {
            sample.lag1 = (0.4 * scale) as f32;
            sample.lag2 = (1.35 * scale) as f32;
        } else if index % 100 < 99 {
            let growth = noise.uniform(1.0, 6.0) * scale;
            sample.lag1 = (0.4 * scale) as f32;
            sample.lag2 = (0.96 * scale + growth) as f32;
            sample.level = (base_level * wobble + 2.5 * growth) as f32;
        } else {
            let jump = noise.uniform(30.0, 50.0) * scale;
            sample.level = jump as f32;
            sample.lag1 = jump as f32;
            sample.lag2 = jump as f32;
        }
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    for luma in [64.0_f32, 128.0, 192.0] {
        let predicted = fit.predict(luma, 0.0, 0.0, 0.0);
        assert!(
            predicted.is_finite()
                && f64::from(predicted) > 0.05 * base_level
                && f64::from(predicted) < 3.0 * base_level,
            "luma {luma}: high-grain Stage 1 over-subtraction must stay near base_level \
             (predicted={predicted:.4}, base_level={base_level}, gamma={:?})",
            fit.gamma
        );
    }
}

#[test]
fn luma_varying_scene_with_textured_highlight_leak_preserves_low_grain_highlight() {
    let mut noise = Noise::new(108);
    let midtone_level = 12.0_f64;
    let highlight_level = 1.0_f64;
    let mut samples = Vec::with_capacity(CELLS);

    for index in 0..CELLS {
        if index % 10 < 7 {
            // 70% dark-to-midtone cells anchoring stage1_flat ~ 12.0 across k64..k128; 2/7 have
            // linear gradient leak so gamma[0] ~ 0.5 while the calm median stays cleanly at 12.0.
            let luma = noise.uniform(48.0, 128.0);
            let wobble = (LOG_NOISE * noise.gaussian()).exp();
            let mut sample = plain_sample(midtone_level * wobble, luma);
            if index % 10 < 2 {
                let gradient = noise.uniform(20.0, 60.0);
                sample.gradient = gradient as f32;
                sample.level = (midtone_level * wobble + 0.5 * gradient) as f32;
                sample.lag1 = sample.level;
                sample.lag2 = sample.level;
            }
            samples.push(sample);
        } else {
            // 30% low-grain highlight cells near k192 (true level = 1.0); 1/3 carry textured
            // highlight leak with residual bias so down-weighting by local grain (1.0) rather
            // than scene median (12.0) keeps k192 near 1.0.
            let luma = noise.uniform(192.0, 224.0);
            let wobble = (LOG_NOISE * noise.gaussian()).exp();
            let mut sample = plain_sample(highlight_level * wobble, luma);
            if index % 10 == 9 {
                let gradient = noise.uniform(10.0, 14.0);
                sample.gradient = gradient as f32;
                sample.level = (highlight_level * wobble + 0.5 * gradient + 3.0) as f32;
                sample.lag1 = sample.level;
                sample.lag2 = sample.level;
            }
            samples.push(sample);
        }
    }

    let fit = fit_scene(&samples, LIMITS);
    let midtone = fit.predict(128.0, 0.0, 0.0, 0.0);
    let highlight = fit.predict(192.0, 0.0, 0.0, 0.0);
    assert_near(
        midtone,
        midtone_level,
        0.10,
        &format!("midtone 128 (gamma={:?})", fit.gamma),
    );
    assert_near(
        highlight,
        highlight_level,
        0.20,
        &format!("low-grain highlight 192 (gamma={:?})", fit.gamma),
    );
}

#[test]
fn near_collapse_stage1_over_subtraction_does_not_explode_from_zero_leak_jump_cells() {
    let mut noise = Noise::new(109);
    let base_level = 0.5_f64;
    let mut samples = Vec::with_capacity(CELLS);

    for index in 0..CELLS {
        let luma = noise.uniform(LUMA_RANGE.0, LUMA_RANGE.1);
        let wobble = (LOG_NOISE * noise.gaussian()).exp();
        let mut sample = plain_sample(base_level * wobble, luma);

        if index % 100 < 60 {
            // 60% calm cells tuned so ~45-49% over-subtract while raw_stage1_flat lands near
            // ~0.005 (above 10 * LEVEL_FLOOR, yet tiny enough for 1% zero-leak jump cells to
            // hijack the median without the over-subtracted weight check).
            sample.lag1 = 0.4;
            sample.lag2 = 1.158;
        } else if index % 100 < 99 {
            let growth = noise.uniform(1.0, 6.0);
            sample.lag1 = 0.4;
            sample.lag2 = (0.96 + growth) as f32;
            sample.level = (base_level * wobble + 2.5 * growth) as f32;
        } else {
            let jump = noise.uniform(30.0, 50.0);
            sample.level = jump as f32;
            sample.lag1 = jump as f32;
            sample.lag2 = jump as f32;
        }
        samples.push(sample);
    }

    let fit = fit_scene(&samples, LIMITS);
    for luma in [64.0_f32, 128.0, 192.0] {
        let predicted = fit.predict(luma, 0.0, 0.0, 0.0);
        assert!(
            predicted.is_finite()
                && f64::from(predicted) > 0.05 * base_level
                && f64::from(predicted) < 3.0 * base_level,
            "luma {luma}: near-collapse Stage 1 over-subtraction must stay near base_level \
             (predicted={predicted:.6}, base_level={base_level}, gamma={:?})",
            fit.gamma
        );
    }
}
