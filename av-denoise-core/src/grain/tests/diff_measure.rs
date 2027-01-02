use super::synthetic::{ar_field, gaussian_field, sample_std};
use crate::grain::consts::{AR_COEFFS, AR_OFFSETS, CURVE_KNOTS, CURVE_LUMA_KNOTS, LAG_COUNT};
use crate::grain::diff_measure::{
    DiffBitDepth,
    DiffClipMargins,
    DiffFrameFormat,
    DiffFrameView,
    DiffWindowAccumulator,
    measure_diff_frame,
    measure_diff_frame_with_strips,
    measure_temporal_lag1_corr,
};
use crate::grain::fit::{ar_spectrum, yule_walker_ridge};

fn eval_piecewise_linear(curve: &[f64; CURVE_KNOTS], luma_8bit: f64) -> f64 {
    let y = luma_8bit.clamp(0.0, 255.0);
    for seg in 0..CURVE_KNOTS - 1 {
        let x0 = f64::from(CURVE_LUMA_KNOTS[seg]);
        let x1 = f64::from(CURVE_LUMA_KNOTS[seg + 1]);
        if y <= x1 {
            let t = (y - x0) / (x1 - x0);
            return curve[seg] * (1.0 - t) + curve[seg + 1] * t;
        }
    }

    curve[CURVE_KNOTS - 1]
}

fn encode_plane(samples: &[u16], depth: DiffBitDepth) -> Vec<u8> {
    match depth {
        DiffBitDepth::Eight => samples.iter().map(|&v| v as u8).collect(),
        DiffBitDepth::Ten | DiffBitDepth::Twelve => {
            let mut out = Vec::with_capacity(samples.len() * 2);
            for &v in samples {
                out.extend_from_slice(&v.to_le_bytes());
            }

            out
        },
    }
}

fn legal_bounds(depth: DiffBitDepth, full_range: bool, chroma: bool) -> (i32, i32) {
    if full_range {
        (0, (1i32 << depth.bits()) - 1)
    } else {
        let shift = depth.shift_to_8();
        let hi_8 = if chroma { 240 } else { 235 };
        (16 << shift, hi_8 << shift)
    }
}

fn set_ar_weight(weights: &mut [f64; AR_COEFFS], offset: (i32, i32), value: f64) {
    let idx = AR_OFFSETS
        .iter()
        .position(|&candidate| candidate == offset)
        .expect("offset exists");
    weights[idx] = value;
}

fn log_spectral_distance(lhs: &[f64], rhs: &[f64]) -> f64 {
    let mean_l = lhs.iter().sum::<f64>() / lhs.len() as f64;
    let mean_r = rhs.iter().sum::<f64>() / rhs.len() as f64;
    let sum_sq: f64 = lhs
        .iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| ((a / mean_l).ln() - (b / mean_r).ln()).powi(2))
        .sum();
    (sum_sq / lhs.len() as f64).sqrt()
}

#[test]
fn synthetic_five_knot_curve_recovery_across_8_10_12_bit_studio_and_full_range() {
    let true_curve = [2.0 / 255.0, 4.0 / 255.0, 7.0 / 255.0, 5.0 / 255.0, 3.0 / 255.0];
    let width = 512usize;
    let height = 256usize;
    let frames = 4usize;

    for depth in [DiffBitDepth::Eight, DiffBitDepth::Ten, DiffBitDepth::Twelve] {
        for full_range in [false, true] {
            let format = DiffFrameFormat {
                width: width as u32,
                height: height as u32,
                depth,
                full_range,
                measure_chroma: false,
            };
            let margins = DiffClipMargins::from_commanded(&true_curve, None);
            let mut acc = DiffWindowAccumulator::new(0, format, margins);
            let (legal_lo, legal_hi) = legal_bounds(depth, full_range, false);
            let max_val = depth.max_value();
            let shift = depth.shift_to_8();

            // Build base ramp across legal range plus studio letterbox bars (Y=16) and highlights (Y=235).
            let mut base_samples = vec![0u16; width * height];
            for y in 0..height {
                for x in 0..width {
                    let val = if !full_range && y < 24 {
                        16 << shift
                    } else if !full_range && y >= height - 24 {
                        235 << shift
                    } else {
                        let frac = x as f64 / (width - 1) as f64;
                        (legal_lo as f64 + frac * (legal_hi - legal_lo) as f64).round() as i32
                    };
                    base_samples[y * width + x] = val as u16;
                }
            }
            let base_bytes = encode_plane(&base_samples, depth);

            for frame_idx in 0..frames {
                let noise = gaussian_field(width, height, 1000 + frame_idx as u64 * 97 + depth.bits() as u64);
                let mut fgs_samples = vec![0u16; width * height];
                for i in 0..width * height {
                    let b = i32::from(base_samples[i]);
                    let y_bin = (b >> shift).min(255) as f64;
                    let sigma = eval_piecewise_linear(&true_curve, y_bin);
                    let g = (noise[i] * sigma * max_val).round() as i32;
                    fgs_samples[i] = (b + g).clamp(legal_lo, legal_hi) as u16;
                }
                let fgs_bytes = encode_plane(&fgs_samples, depth);
                let base_view = DiffFrameView {
                    y: &base_bytes,
                    chroma: None,
                };
                let fgs_view = DiffFrameView {
                    y: &fgs_bytes,
                    chroma: None,
                };
                acc.push_frame(&base_view, &fgs_view).expect("valid frame push");
            }

            let m = acc.finish();
            if !full_range {
                assert_eq!(
                    m.luma_histogram[16], 0,
                    "letterbox Y=16 must be excluded by base-only studio margin ({depth:?})"
                );
            }

            for (k, &want) in true_curve.iter().enumerate() {
                assert!(
                    m.luma.populated[k],
                    "knot {k} should be populated ({depth:?}, full_range={full_range})"
                );
                let rel_err = (m.luma.sigma_curve[k] - want).abs() / want;
                assert!(
                    rel_err < 0.03,
                    "depth={depth:?} full_range={full_range} knot {k}: got {} vs {want} (rel_err={rel_err:.4})",
                    m.luma.sigma_curve[k],
                );
            }
        }
    }
}

#[test]
fn chroma_420_luma_indexing_recovers_distinct_cb_and_cr_curves() {
    let luma_curve = [3.0 / 255.0; CURVE_KNOTS];
    let cb_curve = [1.5 / 255.0, 2.5 / 255.0, 4.0 / 255.0, 5.5 / 255.0, 3.0 / 255.0];
    let cr_curve = [4.5 / 255.0, 3.5 / 255.0, 2.5 / 255.0, 2.0 / 255.0, 1.5 / 255.0];
    let width = 256usize;
    let height = 256usize;
    let cw = width / 2;
    let ch = height / 2;
    let frames = 4usize;

    for depth in [DiffBitDepth::Eight, DiffBitDepth::Ten, DiffBitDepth::Twelve] {
        let format = DiffFrameFormat {
            width: width as u32,
            height: height as u32,
            depth,
            full_range: true,
            measure_chroma: true,
        };
        let margins = DiffClipMargins::from_commanded(&luma_curve, Some(&[cb_curve, cr_curve]));
        let mut acc = DiffWindowAccumulator::new(1, format, margins);
        let (legal_lo_c, legal_hi_c) = legal_bounds(depth, true, true);
        let max_val = depth.max_value();
        let shift = depth.shift_to_8();

        let mut base_y = vec![0u16; width * height];
        for y in 0..height {
            for x in 0..width {
                let luma = ((x as f64 / (width - 1) as f64) * max_val).round() as u16;
                base_y[y * width + x] = luma;
            }
        }
        let mid_c = (128u16) << shift;
        let base_cb = vec![mid_c; cw * ch];
        let base_cr = vec![mid_c; cw * ch];

        let base_y_bytes = encode_plane(&base_y, depth);
        let base_cb_bytes = encode_plane(&base_cb, depth);
        let base_cr_bytes = encode_plane(&base_cr, depth);

        for frame_idx in 0..frames {
            let n_cb = gaussian_field(cw, ch, 2000 + frame_idx as u64 * 131 + depth.bits() as u64);
            let n_cr = gaussian_field(cw, ch, 5000 + frame_idx as u64 * 131 + depth.bits() as u64);
            let mut fgs_cb = vec![0u16; cw * ch];
            let mut fgs_cr = vec![0u16; cw * ch];

            for cy in 0..ch {
                let ly = (2 * cy).min(height - 1);
                for cx in 0..cw {
                    let lx0 = (2 * cx).min(width - 1);
                    let lx1 = (2 * cx + 1).min(width - 1);
                    let avg_luma =
                        (i32::from(base_y[ly * width + lx0]) + i32::from(base_y[ly * width + lx1]) + 1) >> 1;
                    let y_bin = (avg_luma >> shift).min(255) as f64;
                    let idx = cy * cw + cx;
                    let g_cb = (n_cb[idx] * eval_piecewise_linear(&cb_curve, y_bin) * max_val).round() as i32;
                    let g_cr = (n_cr[idx] * eval_piecewise_linear(&cr_curve, y_bin) * max_val).round() as i32;
                    fgs_cb[idx] = (i32::from(mid_c) + g_cb).clamp(legal_lo_c, legal_hi_c) as u16;
                    fgs_cr[idx] = (i32::from(mid_c) + g_cr).clamp(legal_lo_c, legal_hi_c) as u16;
                }
            }

            let fgs_cb_bytes = encode_plane(&fgs_cb, depth);
            let fgs_cr_bytes = encode_plane(&fgs_cr, depth);
            let base_view = DiffFrameView {
                y: &base_y_bytes,
                chroma: Some((&base_cb_bytes, &base_cr_bytes)),
            };
            let fgs_view = DiffFrameView {
                y: &base_y_bytes,
                chroma: Some((&fgs_cb_bytes, &fgs_cr_bytes)),
            };
            acc.push_frame(&base_view, &fgs_view).expect("valid chroma push");
        }

        let m = acc.finish();
        let chroma = m.chroma.expect("chroma measurement present");
        for (plane_idx, expected) in [cb_curve, cr_curve].iter().enumerate() {
            for (k, &want) in expected.iter().enumerate() {
                assert!(
                    chroma[plane_idx].populated[k],
                    "depth={depth:?} plane {plane_idx} knot {k} not populated"
                );
                let rel_err = (chroma[plane_idx].sigma_curve[k] - want).abs() / want;
                assert!(
                    rel_err < 0.04,
                    "depth={depth:?} plane {plane_idx} knot {k}: got {} vs {want} (rel_err={rel_err:.4})",
                    chroma[plane_idx].sigma_curve[k],
                );
            }
        }
    }
}

#[test]
fn unbiased_autocov_recovers_ar_spectrum_on_flat_and_noisy_base() {
    let mut true_weights = [0.0f64; AR_COEFFS];
    set_ar_weight(&mut true_weights, (0, -1), 0.35);
    set_ar_weight(&mut true_weights, (-1, 0), 0.25);
    let true_spec = ar_spectrum(&true_weights);

    let width = 320usize;
    let height = 256usize;
    let frames = 4usize;
    let depth = DiffBitDepth::Ten;
    let max_val = depth.max_value();
    let format = DiffFrameFormat {
        width: width as u32,
        height: height as u32,
        depth,
        full_range: false,
        measure_chroma: false,
    };
    let margins = DiffClipMargins::default();

    for noisy_base in [false, true] {
        let mut acc = DiffWindowAccumulator::new(0, format, margins);
        for f in 0..frames {
            let base_noise = if noisy_base {
                gaussian_field(width, height, 800 + f as u64 * 17)
            } else {
                vec![0.0; width * height]
            };
            let mut base_y = vec![0u16; width * height];
            for i in 0..width * height {
                let b = (512.0 + base_noise[i] * (6.0 / 255.0) * max_val)
                    .round()
                    .clamp(64.0, 940.0) as u16;
                base_y[i] = b;
            }

            let raw_ar = ar_field(&true_weights, width, height, 3000 + f as u64 * 41);
            let ar_std = sample_std(&raw_ar);
            let mut fgs_y = vec![0u16; width * height];
            for i in 0..width * height {
                let g = (raw_ar[i] / ar_std * (6.0 / 255.0) * max_val).round() as i32;
                fgs_y[i] = (i32::from(base_y[i]) + g).clamp(64, 940) as u16;
            }

            let base_bytes = encode_plane(&base_y, depth);
            let fgs_bytes = encode_plane(&fgs_y, depth);
            acc.push_frame(
                &DiffFrameView {
                    y: &base_bytes,
                    chroma: None,
                },
                &DiffFrameView {
                    y: &fgs_bytes,
                    chroma: None,
                },
            )
            .expect("valid push");
        }

        let m = acc.finish();
        assert!(
            m.luma.autocov_pixels >= 50_000.0,
            "noisy_base={noisy_base} should accumulate >= 50k smooth pixels, got {}",
            m.luma.autocov_pixels
        );

        let mut packed = [0.0f64; LAG_COUNT + 1];
        packed[..LAG_COUNT].copy_from_slice(&m.luma.autocov);
        packed[LAG_COUNT] = 1.0;
        let solved = yule_walker_ridge(&packed, 0.0).expect("direct yule_walker solves without undo");
        let got_spec = ar_spectrum(&solved);
        let lsd = log_spectral_distance(&got_spec, &true_spec);
        assert!(
            lsd < 0.03,
            "noisy_base={noisy_base}: expected LSD < 0.03, got {lsd:.4}"
        );
    }
}

#[test]
fn dense_texture_falls_back_to_nonsmooth_autocov() {
    let mut true_weights = [0.0f64; AR_COEFFS];
    set_ar_weight(&mut true_weights, (0, -1), 0.35);
    set_ar_weight(&mut true_weights, (-1, 0), 0.25);
    let true_spec = ar_spectrum(&true_weights);

    let width = 320usize;
    let height = 256usize;
    let frames = 4usize;
    let depth = DiffBitDepth::Ten;
    let max_val = depth.max_value();
    let format = DiffFrameFormat {
        width: width as u32,
        height: height as u32,
        depth,
        full_range: false,
        measure_chroma: false,
    };

    // High-contrast checkerboard: 60 vs 190 in 8-bit -> range = 130 > DIFF_SMOOTH_RANGE (48).
    let mut base_y = vec![0u16; width * height];
    for y in 0..height {
        for x in 0..width {
            base_y[y * width + x] = if (x + y) % 2 == 0 { 60 << 2 } else { 190 << 2 };
        }
    }
    let base_bytes = encode_plane(&base_y, depth);

    let mut acc = DiffWindowAccumulator::new(0, format, DiffClipMargins::default());
    for f in 0..frames {
        let raw_ar = ar_field(&true_weights, width, height, 7000 + f as u64 * 53);
        let ar_std = sample_std(&raw_ar);
        let mut fgs_y = vec![0u16; width * height];
        for i in 0..width * height {
            let g = (raw_ar[i] / ar_std * (6.0 / 255.0) * max_val).round() as i32;
            fgs_y[i] = (i32::from(base_y[i]) + g).clamp(64, 940) as u16;
        }
        let fgs_bytes = encode_plane(&fgs_y, depth);
        acc.push_frame(
            &DiffFrameView {
                y: &base_bytes,
                chroma: None,
            },
            &DiffFrameView {
                y: &fgs_bytes,
                chroma: None,
            },
        )
        .expect("valid push");
    }

    let m = acc.finish();
    assert!(
        m.luma.autocov_pixels >= 50_000.0,
        "fallback should yield >= 50k pixels, got {}",
        m.luma.autocov_pixels
    );
    let mut packed = [0.0f64; LAG_COUNT + 1];
    packed[..LAG_COUNT].copy_from_slice(&m.luma.autocov);
    packed[LAG_COUNT] = 1.0;
    let solved = yule_walker_ridge(&packed, 0.0).expect("fallback autocov solves");
    let lsd = log_spectral_distance(&ar_spectrum(&solved), &true_spec);
    assert!(lsd < 0.05, "dense texture fallback LSD {lsd:.4} >= 0.05");
}

#[test]
fn multi_strip_accumulation_is_bit_identical_to_single_strip() {
    let width = 320usize;
    let height = 256usize;
    let cw = width / 2;
    let ch = height / 2;
    let depth = DiffBitDepth::Ten;
    let format = DiffFrameFormat {
        width: width as u32,
        height: height as u32,
        depth,
        full_range: false,
        measure_chroma: true,
    };

    let base_y: Vec<u16> = (0..width * height).map(|i| (128 + (i % 640)) as u16).collect();
    let base_cb: Vec<u16> = (0..cw * ch).map(|i| (400 + (i % 200)) as u16).collect();
    let base_cr: Vec<u16> = (0..cw * ch).map(|i| (420 + (i % 180)) as u16).collect();

    let ny = gaussian_field(width, height, 11);
    let ncb = gaussian_field(cw, ch, 22);
    let ncr = gaussian_field(cw, ch, 33);
    let fgs_y: Vec<u16> = base_y
        .iter()
        .zip(&ny)
        .map(|(&b, &n)| (i32::from(b) + (n * 18.0).round() as i32).clamp(64, 940) as u16)
        .collect();
    let fgs_cb: Vec<u16> = base_cb
        .iter()
        .zip(&ncb)
        .map(|(&b, &n)| (i32::from(b) + (n * 12.0).round() as i32).clamp(64, 960) as u16)
        .collect();
    let fgs_cr: Vec<u16> = base_cr
        .iter()
        .zip(&ncr)
        .map(|(&b, &n)| (i32::from(b) + (n * 10.0).round() as i32).clamp(64, 960) as u16)
        .collect();

    let by = encode_plane(&base_y, depth);
    let bcb = encode_plane(&base_cb, depth);
    let bcr = encode_plane(&base_cr, depth);
    let fy = encode_plane(&fgs_y, depth);
    let fcb = encode_plane(&fgs_cb, depth);
    let fcr = encode_plane(&fgs_cr, depth);

    let base_view = DiffFrameView {
        y: &by,
        chroma: Some((&bcb, &bcr)),
    };
    let fgs_view = DiffFrameView {
        y: &fy,
        chroma: Some((&fcb, &fcr)),
    };
    let margins = DiffClipMargins::default();

    let stats_1 = measure_diff_frame_with_strips(&base_view, &fgs_view, format, margins, 1)
        .expect("single-strip succeeds");
    let stats_4 = measure_diff_frame_with_strips(&base_view, &fgs_view, format, margins, 4)
        .expect("multi-strip succeeds");
    assert_eq!(stats_1, stats_4, "raw stats must be bit-identical");

    let mut acc_1 = DiffWindowAccumulator::new(7, format, margins);
    acc_1.push_stats(&stats_1);
    let m1 = acc_1.finish();

    let mut acc_4 = DiffWindowAccumulator::new(7, format, margins);
    acc_4.push_stats(&stats_4);
    let m4 = acc_4.finish();

    assert_eq!(m1.luma.frame_sigma.to_bits(), m4.luma.frame_sigma.to_bits());
    for k in 0..CURVE_KNOTS {
        assert_eq!(m1.luma.sigma_curve[k].to_bits(), m4.luma.sigma_curve[k].to_bits());
    }

    for l in 0..LAG_COUNT {
        assert_eq!(m1.luma.autocov[l].to_bits(), m4.luma.autocov[l].to_bits());
    }
    let c1 = m1.chroma.expect("chroma present");
    let c4 = m4.chroma.expect("chroma present");
    for p in 0..2 {
        assert_eq!(c1[p].frame_sigma.to_bits(), c4[p].frame_sigma.to_bits());
        for l in 0..LAG_COUNT {
            assert_eq!(c1[p].autocov[l].to_bits(), c4[p].autocov[l].to_bits());
        }
    }
}

#[test]
fn odd_dimensions_and_tiny_frames_skip_autocov_without_panicking() {
    for depth in [DiffBitDepth::Eight, DiffBitDepth::Ten] {
        // 17x13: cells_x = 2 < 3 and cells_y = 1 < 2 -> autocov skipped cleanly.
        let tiny_fmt = DiffFrameFormat {
            width: 17,
            height: 13,
            depth,
            full_range: true,
            measure_chroma: true,
        };
        let (cw, ch) = tiny_fmt.chroma_dims();
        let mid = 128u16 << depth.shift_to_8();
        let by = encode_plane(&vec![mid; 17 * 13], depth);
        let bc = encode_plane(&vec![mid; (cw * ch) as usize], depth);
        let fy = encode_plane(&vec![mid + 2; 17 * 13], depth);
        let fc = encode_plane(&vec![mid + 1; (cw * ch) as usize], depth);
        let base_view = DiffFrameView {
            y: &by,
            chroma: Some((&bc, &bc)),
        };
        let fgs_view = DiffFrameView {
            y: &fy,
            chroma: Some((&fc, &fc)),
        };
        let mut acc = DiffWindowAccumulator::new(0, tiny_fmt, DiffClipMargins::default());
        acc.push_frame(&base_view, &fgs_view)
            .expect("tiny odd frame succeeds");
        let m = acc.finish();
        assert_eq!(m.luma.autocov_pixels, 0.0);
        assert!(m.luma.frame_sigma.is_finite());

        // 33x25: odd dimensions with interior 8x8 cells.
        let odd_fmt = DiffFrameFormat {
            width: 33,
            height: 25,
            depth,
            full_range: true,
            measure_chroma: true,
        };
        let (ocw, och) = odd_fmt.chroma_dims();
        let oby = encode_plane(&vec![mid; 33 * 25], depth);
        let obc = encode_plane(&vec![mid; (ocw * och) as usize], depth);
        let ofy = encode_plane(
            &(0..33 * 25).map(|i| mid + ((i % 5) as u16)).collect::<Vec<_>>(),
            depth,
        );
        let ofc = encode_plane(
            &(0..(ocw * och) as usize)
                .map(|i| mid + ((i % 3) as u16))
                .collect::<Vec<_>>(),
            depth,
        );
        let mut odd_acc = DiffWindowAccumulator::new(0, odd_fmt, DiffClipMargins::default());
        odd_acc
            .push_frame(
                &DiffFrameView {
                    y: &oby,
                    chroma: Some((&obc, &obc)),
                },
                &DiffFrameView {
                    y: &ofy,
                    chroma: Some((&ofc, &ofc)),
                },
            )
            .expect("odd frame with interior cells succeeds");
        let om = odd_acc.finish();
        assert!(om.luma.frame_sigma.is_finite());
        assert!(om.luma.autocov.iter().all(|v| v.is_finite()));
    }

    // Mismatched slice lengths and missing chroma return Err.
    let fmt = DiffFrameFormat {
        width: 16,
        height: 16,
        depth: DiffBitDepth::Eight,
        full_range: true,
        measure_chroma: true,
    };
    let ok_y = vec![128u8; 256];
    let short_y = vec![128u8; 100];
    let ok_c = vec![128u8; 64];
    assert!(
        measure_diff_frame(
            &DiffFrameView {
                y: &short_y,
                chroma: Some((&ok_c, &ok_c)),
            },
            &DiffFrameView {
                y: &ok_y,
                chroma: Some((&ok_c, &ok_c)),
            },
            fmt,
            DiffClipMargins::default(),
        )
        .is_err()
    );
    assert!(
        measure_diff_frame(
            &DiffFrameView {
                y: &ok_y,
                chroma: None,
            },
            &DiffFrameView {
                y: &ok_y,
                chroma: Some((&ok_c, &ok_c)),
            },
            fmt,
            DiffClipMargins::default(),
        )
        .is_err()
    );
}

#[test]
fn temporal_lag1_corr_distinguishes_frozen_from_fresh_grain() {
    let width = 128usize;
    let height = 128usize;
    let format = DiffFrameFormat {
        width: width as u32,
        height: height as u32,
        depth: DiffBitDepth::Eight,
        full_range: true,
        measure_chroma: false,
    };
    let base = vec![128u8; width * height];
    let n0 = gaussian_field(width, height, 42);
    let n1 = gaussian_field(width, height, 99);
    let fgs0: Vec<u8> = n0
        .iter()
        .map(|&v| (128 + (v * 8.0).round() as i32).clamp(0, 255) as u8)
        .collect();
    let fgs1: Vec<u8> = n1
        .iter()
        .map(|&v| (128 + (v * 8.0).round() as i32).clamp(0, 255) as u8)
        .collect();

    let base_v = DiffFrameView {
        y: &base,
        chroma: None,
    };
    let fgs0_v = DiffFrameView {
        y: &fgs0,
        chroma: None,
    };
    let fgs1_v = DiffFrameView {
        y: &fgs1,
        chroma: None,
    };

    let frozen = measure_temporal_lag1_corr(
        &base_v,
        &fgs0_v,
        &base_v,
        &fgs0_v,
        format,
        DiffClipMargins::default(),
    )
    .expect("frozen succeeds")
    .expect("frozen has valid samples");
    assert!(frozen > 0.99, "expected frozen corr > 0.99, got {frozen}");

    let fresh = measure_temporal_lag1_corr(
        &base_v,
        &fgs0_v,
        &base_v,
        &fgs1_v,
        format,
        DiffClipMargins::default(),
    )
    .expect("fresh succeeds")
    .expect("fresh has valid samples");
    assert!(fresh.abs() < 0.05, "expected fresh |corr| < 0.05, got {fresh}");
}

#[test]
fn measure_diff_frame_with_scratch_matches_multi_strip_bit_identically() {
    use crate::grain::diff_measure::{DiffScratch, measure_diff_frame_with_scratch};

    let width = 320usize;
    let height = 256usize;
    let cw = width / 2;
    let ch = height / 2;
    let mut scratch = DiffScratch::default();

    for depth in [DiffBitDepth::Eight, DiffBitDepth::Ten, DiffBitDepth::Twelve] {
        let format = DiffFrameFormat {
            width: width as u32,
            height: height as u32,
            depth,
            full_range: false,
            measure_chroma: true,
        };
        let shift = depth.shift_to_8();
        let max_code = (1u32 << depth.bits()) - 1;
        let base_y: Vec<u16> = (0..width * height)
            .map(|i| (((32 + (i % 160)) as u32) << shift) as u16)
            .collect();
        let base_cb: Vec<u16> = (0..cw * ch)
            .map(|i| (((100 + (i % 50)) as u32) << shift) as u16)
            .collect();
        let base_cr: Vec<u16> = (0..cw * ch)
            .map(|i| (((105 + (i % 45)) as u32) << shift) as u16)
            .collect();

        let ny = gaussian_field(width, height, 101 + u64::from(shift));
        let ncb = gaussian_field(cw, ch, 202 + u64::from(shift));
        let ncr = gaussian_field(cw, ch, 303 + u64::from(shift));
        let fgs_y: Vec<u16> = base_y
            .iter()
            .zip(&ny)
            .map(|(&b, &n)| {
                (i32::from(b) + (n * f64::from(6 << shift)).round() as i32).clamp(0, max_code as i32) as u16
            })
            .collect();
        let fgs_cb: Vec<u16> = base_cb
            .iter()
            .zip(&ncb)
            .map(|(&b, &n)| {
                (i32::from(b) + (n * f64::from(4 << shift)).round() as i32).clamp(0, max_code as i32) as u16
            })
            .collect();
        let fgs_cr: Vec<u16> = base_cr
            .iter()
            .zip(&ncr)
            .map(|(&b, &n)| {
                (i32::from(b) + (n * f64::from(4 << shift)).round() as i32).clamp(0, max_code as i32) as u16
            })
            .collect();

        let by = encode_plane(&base_y, depth);
        let bcb = encode_plane(&base_cb, depth);
        let bcr = encode_plane(&base_cr, depth);
        let fy = encode_plane(&fgs_y, depth);
        let fcb = encode_plane(&fgs_cb, depth);
        let fcr = encode_plane(&fgs_cr, depth);

        let base_view = DiffFrameView {
            y: &by,
            chroma: Some((&bcb, &bcr)),
        };
        let fgs_view = DiffFrameView {
            y: &fy,
            chroma: Some((&fcb, &fcr)),
        };
        let margins = DiffClipMargins::default();

        let ref_stats = measure_diff_frame(&base_view, &fgs_view, format, margins).expect("ref succeeds");
        let scratch_stats =
            measure_diff_frame_with_scratch(&base_view, &fgs_view, format, margins, [true; 3], &mut scratch)
                .expect("scratch succeeds");
        assert_eq!(
            scratch_stats, ref_stats,
            "scratch diff stats must match multi-strip bit-identically for {depth:?}"
        );
        assert!(
            scratch_stats.smooth_pixels()[0] > 0,
            "smooth_pixels should report non-zero luma pixels for {depth:?}"
        );

        let no_ns_stats =
            measure_diff_frame_with_scratch(&base_view, &fgs_view, format, margins, [false; 3], &mut scratch)
                .expect("scratch without nonsmooth succeeds");
        assert_eq!(
            no_ns_stats.smooth_pixels(),
            ref_stats.smooth_pixels(),
            "smooth_pixels must be unaffected by need_nonsmooth=false"
        );

        let mut acc_serial = DiffWindowAccumulator::new(0, format, margins);
        acc_serial.push_frame(&base_view, &fgs_view).expect("serial push");
        let mut acc_scratch = DiffWindowAccumulator::new(0, format, margins);
        acc_scratch.push_stats(&scratch_stats);
        assert_eq!(
            acc_scratch.finish(),
            acc_serial.finish(),
            "DiffWindowAccumulator output must match bit-identically for {depth:?}"
        );
    }
}
