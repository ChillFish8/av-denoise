use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::Command;

use av1_fgs::{FilmGrainParams, GrainTable, Subsampling, read_ivf_grain_params, rewrite_ivf, scan_ivf};

const WIDTH: usize = 128;
const HEIGHT: usize = 96;
const FRAMES: usize = 24;

/// 24-frame (`24 fps`) caller-supplied `filmgrn1` table exercising all 6 AV1 §5.9.30 spans:
/// - Frames `0..4`: lag 3, overlap 1, active Y/Cb/Cr, custom chroma mult/luma_mult/offset, non-zero cross-coeffs
/// - Frames `4..8`: explicit `apply_grain = 0` gap
/// - Frames `8..12`: `update_params = 0` reusing entry 0 with a new seed
/// - Frames `12..16`: lag 1, overlap 0, `chroma_scaling_from_luma = 1`, non-default shifts
/// - Frames `16..20`: lag 0, overlap 1, luma-only photon-noise style
/// - Frames `20..24`: uncovered tail gap (`apply_grain = 0`)
const E2E_GRAIN_TABLE: &str = "\
filmgrn1
E 0 1666667 1 12345 1
\tp 3 7 1 8 0 1 140 180 240 132 200 264
\tsY 5 0 48 64 56 128 64 192 52 255 44
\tsCb 3 0 40 128 52 255 40
\tsCr 4 0 38 80 48 180 54 255 38
\tcY 1 -1 2 -2 1 0 -1 2 1 -1 0 2 1 -1 2 0 -1 1 2 -2 3 -1 4 12
\tcCb 1 0 -1 1 0 1 -1 0 1 0 -1 1 0 1 -1 0 1 0 -1 1 2 -1 3 8 6
\tcCr -1 0 1 -1 0 -1 1 0 -1 0 1 -1 0 -1 1 0 -1 0 1 -1 2 1 -3 7 -5
E 1666667 3333333 0 0 0
E 3333333 5000000 1 54321 0
E 5000000 6666667 1 23456 1
\tp 1 6 2 9 1 0 128 192 256 128 192 256
\tsY 4 0 80 85 96 170 88 255 72
\tsCb 0
\tsCr 0
\tcY 4 -2 6 10
\tcCb 3 -1 4 8 5
\tcCr -3 2 5 7 -4
E 6666667 8333333 1 34567 1
\tp 0 7 1 8 0 1 128 192 256 128 192 256
\tsY 4 0 50 85 60 170 55 255 45
\tsCb 0
\tsCr 0
\tcY
\tcCb 0
\tcCr 0
";

fn encode_test_ivf(dir: &Path, name: &str, pix_fmt: &str) -> Option<PathBuf> {
    let path = dir.join(name);
    let source = format!("testsrc2=size={WIDTH}x{HEIGHT}:rate=24");
    let frame_count = FRAMES.to_string();

    let encoders: &[(&str, &[&str])] = &[
        (
            "libaom-av1",
            &[
                "-lag-in-frames",
                "16",
                "-auto-alt-ref",
                "1",
                "-g",
                "16",
                "-cpu-used",
                "8",
            ],
        ),
        ("libsvtav1", &["-g", "16", "-svtav1-params", "film-grain=0"]),
    ];

    for &(encoder, extra) in encoders {
        let status = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", &source])
            .args(["-frames:v", &frame_count, "-pix_fmt", pix_fmt, "-c:v", encoder])
            .args(extra)
            .arg(&path)
            .status();

        if matches!(status, Ok(exit) if exit.success()) {
            return Some(path);
        }
    }

    eprintln!("skipping E2E test: ffmpeg lacks libaom-av1 and libsvtav1");
    None
}

fn decode_ivf_yuv(dir: &Path, ivf_path: &Path, pix_fmt: &str, filmgrain: bool, tag: &str) -> Option<Vec<u8>> {
    let fg_flag = if filmgrain { "1" } else { "0" };
    let yuv_path = dir.join(format!("{tag}.yuv"));

    let dav1d_result = Command::new("dav1d")
        .args(["--input"])
        .arg(ivf_path)
        .args(["--output"])
        .arg(&yuv_path)
        .args([
            "--muxer",
            "yuv",
            "--filmgrain",
            fg_flag,
            "--quiet",
            "--strict",
            "1",
        ])
        .output();

    if let Ok(output) = dav1d_result {
        assert!(
            output.status.success(),
            "dav1d failed on {} (filmgrain={fg_flag}): {}",
            ivf_path.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.stderr.is_empty(),
            "dav1d emitted stderr on {} (filmgrain={fg_flag}): {}",
            ivf_path.display(),
            String::from_utf8_lossy(&output.stderr)
        );

        let bytes = std::fs::read(&yuv_path).expect("dav1d yuv output reads");
        return Some(bytes);
    }

    let ffmpeg_result = Command::new("ffmpeg")
        .args(["-v", "error", "-c:v", "libdav1d", "-filmgrain", fg_flag, "-i"])
        .arg(ivf_path)
        .args(["-f", "rawvideo", "-pix_fmt", pix_fmt, "-"])
        .output();

    if let Ok(output) = ffmpeg_result {
        assert!(
            output.status.success(),
            "ffmpeg libdav1d failed on {} (filmgrain={fg_flag}): {}",
            ivf_path.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.stderr.is_empty(),
            "ffmpeg libdav1d emitted stderr on {} (filmgrain={fg_flag}): {}",
            ivf_path.display(),
            String::from_utf8_lossy(&output.stderr)
        );

        return Some(output.stdout);
    }

    eprintln!("skipping E2E test: neither dav1d nor ffmpeg libdav1d is available");
    None
}

fn plane_rms_u8(lhs: &[u8], rhs: &[u8]) -> f64 {
    assert_eq!(lhs.len(), rhs.len());
    let sum_sq: f64 = lhs
        .iter()
        .zip(rhs)
        .map(|(&left, &right)| {
            let diff = f64::from(left) - f64::from(right);
            diff * diff
        })
        .sum();

    (sum_sq / lhs.len() as f64).sqrt()
}

fn plane_rms_u16_le(lhs: &[u8], rhs: &[u8]) -> f64 {
    assert_eq!(lhs.len(), rhs.len());
    let left_chunks = lhs.as_chunks::<2>().0;
    let right_chunks = rhs.as_chunks::<2>().0;
    let sum_sq: f64 = left_chunks
        .iter()
        .zip(right_chunks)
        .map(|(&left_bytes, &right_bytes)| {
            let left = f64::from(u16::from_le_bytes(left_bytes));
            let right = f64::from(u16::from_le_bytes(right_bytes));
            let diff = left - right;
            diff * diff
        })
        .sum();

    (sum_sq / left_chunks.len() as f64).sqrt()
}

fn plane_rms(lhs: &[u8], rhs: &[u8], bit_depth: u8) -> f64 {
    if bit_depth == 8 {
        plane_rms_u8(lhs, rhs)
    } else {
        plane_rms_u16_le(lhs, rhs)
    }
}

fn assert_params_match(
    frame_idx: usize,
    actual: Option<&FilmGrainParams>,
    expected: Option<&FilmGrainParams>,
) {
    match (actual, expected) {
        (None, None) => {},
        (Some(act), Some(exp)) => {
            assert_eq!(act.seed, exp.seed, "frame {frame_idx}: seed");
            assert_eq!(
                act.ar_coeff_lag, exp.ar_coeff_lag,
                "frame {frame_idx}: ar_coeff_lag"
            );
            assert_eq!(act.ar_shift, exp.ar_shift, "frame {frame_idx}: ar_shift");
            assert_eq!(
                act.scaling_shift, exp.scaling_shift,
                "frame {frame_idx}: scaling_shift"
            );
            assert_eq!(
                act.grain_scale_shift, exp.grain_scale_shift,
                "frame {frame_idx}: grain_scale_shift"
            );
            assert_eq!(
                act.overlap_flag, exp.overlap_flag,
                "frame {frame_idx}: overlap_flag"
            );
            assert_eq!(act.luma_points, exp.luma_points, "frame {frame_idx}: luma_points");
            assert_eq!(
                act.luma_ar_coeffs, exp.luma_ar_coeffs,
                "frame {frame_idx}: luma_ar_coeffs"
            );

            match (&act.chroma, &exp.chroma) {
                (None, None) => {},
                (Some(act_c), Some(exp_c)) => {
                    assert_eq!(
                        act_c.chroma_scaling_from_luma, exp_c.chroma_scaling_from_luma,
                        "frame {frame_idx}: chroma_scaling_from_luma"
                    );
                    assert_eq!(act_c.cb_points, exp_c.cb_points, "frame {frame_idx}: cb_points");
                    assert_eq!(act_c.cr_points, exp_c.cr_points, "frame {frame_idx}: cr_points");
                    assert_eq!(
                        act_c.cb_ar_coeffs, exp_c.cb_ar_coeffs,
                        "frame {frame_idx}: cb_ar_coeffs"
                    );
                    assert_eq!(
                        act_c.cr_ar_coeffs, exp_c.cr_ar_coeffs,
                        "frame {frame_idx}: cr_ar_coeffs"
                    );

                    if !exp_c.chroma_scaling_from_luma && !exp_c.cb_points.is_empty() {
                        assert_eq!(act_c.cb_mult, exp_c.cb_mult, "frame {frame_idx}: cb_mult");
                        assert_eq!(
                            act_c.cb_luma_mult, exp_c.cb_luma_mult,
                            "frame {frame_idx}: cb_luma_mult"
                        );
                        assert_eq!(act_c.cb_offset, exp_c.cb_offset, "frame {frame_idx}: cb_offset");
                    }

                    if !exp_c.chroma_scaling_from_luma && !exp_c.cr_points.is_empty() {
                        assert_eq!(act_c.cr_mult, exp_c.cr_mult, "frame {frame_idx}: cr_mult");
                        assert_eq!(
                            act_c.cr_luma_mult, exp_c.cr_luma_mult,
                            "frame {frame_idx}: cr_luma_mult"
                        );
                        assert_eq!(act_c.cr_offset, exp_c.cr_offset, "frame {frame_idx}: cr_offset");
                    }
                },
                (act_c, exp_c) => {
                    panic!("frame {frame_idx}: chroma mismatch: actual={act_c:?}, expected={exp_c:?}");
                },
            }
        },
        (act, exp) => {
            panic!("frame {frame_idx}: grain presence mismatch: actual={act:?}, expected={exp:?}");
        },
    }
}

fn run_three_part_e2e(pix_fmt: &str, expected_bit_depth: u8) {
    let dir = tempfile::tempdir().expect("tempdir creates");
    let Some(orig_ivf) = encode_test_ivf(dir.path(), "orig.ivf", pix_fmt) else {
        return;
    };

    let table = GrainTable::parse(E2E_GRAIN_TABLE).expect("E2E grain table parses");
    let index = scan_ivf(&orig_ivf).expect("scan original IVF");
    assert_eq!(index.display_frame_count(), FRAMES as u64);
    assert_eq!(index.reused_show_existing(), 0);
    assert_eq!(index.sequence().bit_depth, expected_bit_depth);
    assert_eq!(index.sequence().subsampling, Subsampling::Yuv420);

    let grain_map = table
        .to_frame_grain_map_for_ivf(&index, None)
        .expect("map table to IVF");
    let rewritten_ivf = dir.path().join("rewritten.ivf");
    let out_file = File::create(&rewritten_ivf).expect("create rewritten IVF");
    rewrite_ivf(&orig_ivf, out_file, &index, &grain_map).expect("rewrite IVF succeeds");

    let sample_bytes = if expected_bit_depth == 8 { 1usize } else { 2usize };
    let y_bytes = WIDTH * HEIGHT * sample_bytes;
    let uv_bytes = (WIDTH / 2) * (HEIGHT / 2) * sample_bytes;
    let frame_bytes = y_bytes + 2 * uv_bytes;
    let expected_total_bytes = FRAMES * frame_bytes;

    // Part 1: Zero decode errors + 100% byte-identical base pixels with filmgrain=0.
    let Some(orig_yuv) = decode_ivf_yuv(dir.path(), &orig_ivf, pix_fmt, false, "orig_fg0") else {
        return;
    };
    let Some(rewritten_fg0_yuv) = decode_ivf_yuv(dir.path(), &rewritten_ivf, pix_fmt, false, "rewritten_fg0")
    else {
        return;
    };
    assert_eq!(
        orig_yuv.len(),
        expected_total_bytes,
        "original YUV byte count mismatch"
    );
    assert_eq!(
        rewritten_fg0_yuv.len(),
        expected_total_bytes,
        "rewritten filmgrain=0 YUV byte count mismatch"
    );
    assert_eq!(
        orig_yuv, rewritten_fg0_yuv,
        "rewritten IVF with filmgrain=0 must decode byte-identically to original IVF"
    );

    // Part 2: Exact field-for-field FilmGrainParams parity across all 24 display frames.
    let readback = read_ivf_grain_params(&rewritten_ivf).expect("read_ivf_grain_params succeeds");
    assert_eq!(readback.len(), FRAMES);
    for (frame_idx, actual) in readback.iter().enumerate() {
        let expected = grain_map.get(frame_idx as u64);
        assert_params_match(frame_idx, actual.as_ref(), expected);

        if (4..8).contains(&frame_idx) || (20..24).contains(&frame_idx) {
            assert!(
                actual.is_none(),
                "gap frame {frame_idx} must read back as apply_grain = 0"
            );
        }
    }

    // Part 3: Real dav1d grain rendering with filmgrain=1.
    let Some(rewritten_fg1_yuv) = decode_ivf_yuv(dir.path(), &rewritten_ivf, pix_fmt, true, "rewritten_fg1")
    else {
        return;
    };
    assert_eq!(
        rewritten_fg1_yuv.len(),
        expected_total_bytes,
        "rewritten filmgrain=1 YUV byte count mismatch"
    );

    let min_rms = if expected_bit_depth == 8 { 0.5 } else { 2.0 };
    for frame_idx in 0..FRAMES {
        let base_frame = &rewritten_fg0_yuv[frame_idx * frame_bytes..(frame_idx + 1) * frame_bytes];
        let grain_frame = &rewritten_fg1_yuv[frame_idx * frame_bytes..(frame_idx + 1) * frame_bytes];

        let (base_y, base_uv) = base_frame.split_at(y_bytes);
        let (base_u, base_v) = base_uv.split_at(uv_bytes);
        let (grain_y, grain_uv) = grain_frame.split_at(y_bytes);
        let (grain_u, grain_v) = grain_uv.split_at(uv_bytes);

        let y_rms = plane_rms(base_y, grain_y, expected_bit_depth);
        let u_rms = plane_rms(base_u, grain_u, expected_bit_depth);
        let v_rms = plane_rms(base_v, grain_v, expected_bit_depth);

        match frame_idx {
            0..4 | 8..12 | 12..16 => {
                assert!(
                    y_rms > min_rms,
                    "frame {frame_idx}: expected Y grain RMS > {min_rms}, got {y_rms:.3}"
                );
                assert!(
                    u_rms > min_rms,
                    "frame {frame_idx}: expected U grain RMS > {min_rms}, got {u_rms:.3}"
                );
                assert!(
                    v_rms > min_rms,
                    "frame {frame_idx}: expected V grain RMS > {min_rms}, got {v_rms:.3}"
                );
            },
            16..20 => {
                assert!(
                    y_rms > min_rms,
                    "frame {frame_idx} (luma-only): expected Y grain RMS > {min_rms}, got {y_rms:.3}"
                );
                assert_eq!(
                    base_u, grain_u,
                    "frame {frame_idx} (luma-only): U plane must be byte-identical"
                );
                assert_eq!(
                    base_v, grain_v,
                    "frame {frame_idx} (luma-only): V plane must be byte-identical"
                );
            },
            4..8 | 20..24 => {
                assert_eq!(
                    base_y, grain_y,
                    "frame {frame_idx} (gap): Y plane must be byte-identical"
                );
                assert_eq!(
                    base_u, grain_u,
                    "frame {frame_idx} (gap): U plane must be byte-identical"
                );
                assert_eq!(
                    base_v, grain_v,
                    "frame {frame_idx} (gap): V plane must be byte-identical"
                );
            },
            _ => unreachable!(),
        }
    }
}

#[test]
fn e2e_dav1d_8bit_multi_frame_inter_altref_fgs_table() {
    run_three_part_e2e("yuv420p", 8);
}

#[test]
fn e2e_dav1d_10bit_multi_frame_inter_altref_fgs_table() {
    run_three_part_e2e("yuv420p10le", 10);
}

/// 24-frame (`24 fps`) table exercising all four single-chroma-plane 4:2:0 cases from issue #77:
/// - Frames `0..6`: active Cb + empty Cr (`sCr 0`)
/// - Frames `6..12`: active Cb + all-zero Cr (`sCr 5 0 0 64 0 128 0 192 0 255 0`)
/// - Frames `12..18`: empty Cb (`sCb 0`) + active Cr
/// - Frames `18..24`: all-zero Cb (`sCb 5 0 0 64 0 128 0 192 0 255 0`) + active Cr
const SINGLE_CHROMA_420_TABLE: &str = "\
filmgrn1
E 0 2500000 1 1234 1
\tp 0 6 0 8 0 1 128 192 256 128 192 256
\tsY 2 0 40 255 40
\tsCb 2 0 40 255 40
\tsCr 0
\tcY
\tcCb 0
\tcCr 0
E 2500000 5000000 1 2345 1
\tp 0 6 0 8 0 1 128 192 256 128 192 256
\tsY 2 0 40 255 40
\tsCb 2 0 40 255 40
\tsCr 5 0 0 64 0 128 0 192 0 255 0
\tcY
\tcCb 0
\tcCr 0
E 5000000 7500000 1 3456 1
\tp 0 6 0 8 0 1 128 192 256 128 192 256
\tsY 2 0 40 255 40
\tsCb 0
\tsCr 2 0 40 255 40
\tcY
\tcCb 0
\tcCr 0
E 7500000 9223372036854775807 1 4567 1
\tp 0 6 0 8 0 1 128 192 256 128 192 256
\tsY 2 0 40 255 40
\tsCb 5 0 0 64 0 128 0 192 0 255 0
\tsCr 2 0 40 255 40
\tcY
\tcCb 0
\tcCr 0
";

#[test]
fn e2e_dav1d_420_single_chroma_plane_decodes_cleanly_and_leaves_inactive_plane_untouched() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let Some(input_ivf) = encode_test_ivf(dir.path(), "single_chroma_in.ivf", "yuv420p10le") else {
        return;
    };

    let index = scan_ivf(&input_ivf).expect("scan input IVF");
    let table = GrainTable::parse(SINGLE_CHROMA_420_TABLE).expect("parse single-chroma grain table");
    let grain_map = table
        .to_frame_grain_map_for_ivf(&index, Some((24, 1)))
        .expect("build grain map");

    let rewritten_ivf = dir.path().join("single_chroma_out.ivf");
    let out_file = File::create(&rewritten_ivf).expect("create output IVF");
    rewrite_ivf(&input_ivf, out_file, &index, &grain_map).expect("rewrite IVF");

    let Some(fg0_yuv) = decode_ivf_yuv(dir.path(), &rewritten_ivf, "yuv420p10le", false, "sc_fg0") else {
        return;
    };
    let Some(fg1_yuv) = decode_ivf_yuv(dir.path(), &rewritten_ivf, "yuv420p10le", true, "sc_fg1") else {
        return;
    };

    let sample_bytes = 2usize;
    let y_bytes = WIDTH * HEIGHT * sample_bytes;
    let uv_bytes = (WIDTH / 2) * (HEIGHT / 2) * sample_bytes;
    let frame_bytes = y_bytes + 2 * uv_bytes;
    assert_eq!(fg0_yuv.len(), FRAMES * frame_bytes);
    assert_eq!(fg1_yuv.len(), FRAMES * frame_bytes);

    for frame_idx in 0..FRAMES {
        let base_frame = &fg0_yuv[frame_idx * frame_bytes..(frame_idx + 1) * frame_bytes];
        let grain_frame = &fg1_yuv[frame_idx * frame_bytes..(frame_idx + 1) * frame_bytes];

        let (base_y, base_uv) = base_frame.split_at(y_bytes);
        let (base_u, base_v) = base_uv.split_at(uv_bytes);
        let (grain_y, grain_uv) = grain_frame.split_at(y_bytes);
        let (grain_u, grain_v) = grain_uv.split_at(uv_bytes);

        assert!(
            plane_rms(base_y, grain_y, 10) > 2.0,
            "frame {frame_idx}: expected Y grain"
        );

        if frame_idx < 12 {
            assert!(
                plane_rms(base_u, grain_u, 10) > 2.0,
                "frame {frame_idx}: expected Cb grain"
            );
            assert_eq!(
                in_range_chroma_diffs_10bit(base_v, grain_v),
                0,
                "frame {frame_idx}: inactive Cr plane must have zero grain on all in-range samples"
            );
        } else {
            assert_eq!(
                in_range_chroma_diffs_10bit(base_u, grain_u),
                0,
                "frame {frame_idx}: inactive Cb plane must have zero grain on all in-range samples"
            );
            assert!(
                plane_rms(base_v, grain_v, 10) > 2.0,
                "frame {frame_idx}: expected Cr grain"
            );
        }
    }
}

/// Counts 10-bit limited-range chroma samples (`64..=960`) whose value changed.
///
/// With `clip_to_restricted_range = 1`, AV1 clamps out-of-range samples to `[64, 960]` even when
/// the scaling curve is all zeros, while every in-range sample must remain bit-identical.
fn in_range_chroma_diffs_10bit(base: &[u8], grained: &[u8]) -> usize {
    let (base_samples, _) = base.as_chunks::<2>();
    let (grain_samples, _) = grained.as_chunks::<2>();

    base_samples
        .iter()
        .zip(grain_samples.iter())
        .filter(|&(base_bytes, grain_bytes)| {
            let base_val = u16::from_le_bytes(*base_bytes);
            let grain_val = u16::from_le_bytes(*grain_bytes);
            (64..=960).contains(&base_val) && base_val != grain_val
        })
        .count()
}
