mod cache;
#[cfg(feature = "vulkan")]
mod pass0;

use std::fs::File;
#[cfg(feature = "vulkan")]
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

use av_denoise::avds::{AvdsFrame, AvdsMeta, PlanesMeasured, write_avds};
use av_denoise::grain::{
    DiffBitDepth,
    DiffClipMargins,
    DiffFrameFormat,
    DiffFrameView,
    DiffWindowAccumulator,
};
#[cfg(feature = "vulkan")]
use av_denoise::{Algorithm, ChannelIntent, DenoisingMode, Nl4dOptions, PlaneOptions};
use av_denoise::{ChromaLayout, ChromaSiting, TuningMode};
use av1_fgs::{FilmGrainParams, FrameGrainMap, rewrite_ivf, scan_ivf};
use avtbx_bestsource::IndexCache;
use clap::Parser;

#[cfg(feature = "vulkan")]
use super::{SharedBuffer, grainy_clip};
use crate::cli::{Args, Av1ApplyArgs, DEFAULT_BASE_CACHE_MB, GrainFitArgs, GrainPlane};
use crate::pipeline::av1_apply::{run_av1_apply, run_av1_apply_with_cache_budget};
use crate::pipeline::bestsource::open_bestsource;
#[cfg(feature = "vulkan")]
use crate::pipeline::source::open_y4m;
#[cfg(feature = "vulkan")]
use crate::pipeline::{RunSettings, run_with};
#[cfg(feature = "vulkan")]
use crate::progress::ProgressVisibility;

pub(super) fn test_globals() -> Args {
    Args::parse_from(["av-denoise", "list-devices"])
}

pub(super) fn default_apply_args(input: PathBuf, avds: PathBuf, output: PathBuf) -> Av1ApplyArgs {
    Av1ApplyArgs {
        input,
        avds: Some(avds),
        table: None,
        fps: None,
        output,
        export_table: None,
        passes: 3,
        window_frames: 24,
        tolerance: 0.05,
        temp_dir: None,
        workers: Some(1),
        tune: TuningMode::Off,
        deterministic: false,
        shared_device: false,
        skip_base_scan: false,
        base_cache_mb: DEFAULT_BASE_CACHE_MB,
        fit: GrainFitArgs {
            planes: vec![GrainPlane::Luma, GrainPlane::Chroma],
            fine_noise_floor: 0.5,
            strength: 1.0,
            bit_depth: None,
            static_grain: false,
            no_static: false,
            static_scenes: Vec::new(),
            static_frames: Vec::new(),
        },
    }
}

fn table_apply_args(
    input: PathBuf,
    table: PathBuf,
    output: PathBuf,
    fps: Option<(u64, u64)>,
) -> Av1ApplyArgs {
    Av1ApplyArgs {
        input,
        avds: None,
        table: Some(table),
        fps,
        output,
        export_table: None,
        passes: 3,
        window_frames: 24,
        tolerance: 0.05,
        temp_dir: None,
        workers: None,
        tune: TuningMode::Off,
        deterministic: false,
        shared_device: false,
        skip_base_scan: false,
        base_cache_mb: DEFAULT_BASE_CACHE_MB,
        fit: GrainFitArgs {
            planes: vec![GrainPlane::Luma, GrainPlane::Chroma],
            fine_noise_floor: 0.0,
            strength: 1.0,
            bit_depth: None,
            static_grain: false,
            no_static: false,
            static_scenes: Vec::new(),
            static_frames: Vec::new(),
        },
    }
}

/// Encodes a flat mid-grey 8-bit 4:2:0 AV1 IVF of `width x height` and `frames` frames.
pub(super) fn ffmpeg_flat_av1_ivf(
    directory: &Path,
    name: &str,
    width: u32,
    height: u32,
    frames: u32,
) -> Option<PathBuf> {
    let path = directory.join(name);
    let source = format!("color=c=#808080:size={width}x{height}:rate=25");
    for (encoder, extra) in [
        ("libsvtav1", &["-g", "16", "-svtav1-params", "film-grain=0"][..]),
        ("libaom-av1", &["-g", "16", "-cpu-used", "8"][..]),
    ] {
        let status = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", &source])
            .args([
                "-frames:v",
                &frames.to_string(),
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                encoder,
            ])
            .args(extra)
            .arg(&path)
            .status();

        if matches!(status, Ok(status) if status.success()) {
            return Some(path);
        }
    }

    eprintln!("skipping, ffmpeg has neither libsvtav1 nor libaom-av1");
    None
}

fn write_minimal_avds(path: &Path, width: u32, height: u32, frames: u64) {
    let meta = AvdsMeta {
        writer: "av-denoise test".to_owned(),
        frame_rate: (25, 1),
        width,
        height,
        bit_depth: Some(8),
        subsampling: ChromaLayout::Yuv420,
        chroma_siting: ChromaSiting::Left,
        frames,
        planes_measured: PlanesMeasured::Luma,
    };
    let sigma_val = 6.0f32 / 255.0;
    let mut table = vec![0.0f32; 16 * 47];
    // Strength group 11 covers sigma in [4.24/255, 6.35/255], matching `sigma_val = 6.0/255`.
    let group_start = 11 * 47;
    table[group_start] = sigma_val * sigma_val * 100_000.0;
    table[group_start + 46] = 100_000.0;
    let sigma = vec![sigma_val; 6];
    let rows: Vec<AvdsFrame> = (0..frames)
        .map(|frame| AvdsFrame {
            table: Some(table.clone()),
            frame_sigma: Some(sigma.clone()),
            ..AvdsFrame::unmeasured(frame, 0, frame == 0)
        })
        .collect();

    let file = File::create(path).expect("avds creates");
    write_avds(file, &meta, &rows).expect("avds writes");
}

fn plane_std_u8(samples: &[u8]) -> f64 {
    let count = samples.len() as f64;
    let mean = samples.iter().map(|&sample| f64::from(sample)).sum::<f64>() / count;
    let var = samples
        .iter()
        .map(|&sample| {
            let diff = f64::from(sample) - mean;
            diff * diff
        })
        .sum::<f64>()
        / count;
    var.sqrt()
}

#[test]
fn invalid_ivf_and_dimension_or_frame_mismatch_fail_fast_without_leaving_temp_files() {
    let dir = tempfile::tempdir().expect("tempdir");
    let globals = test_globals();

    // (a) Non-IVF file fails with InvalidIvf before opening .avds.
    let bad_ivf = dir.path().join("not_an_ivf.ivf");
    std::fs::write(&bad_ivf, b"not a valid DKIF file").expect("writes junk");
    let out_a = dir.path().join("out_a.ivf");
    let tbl_a = dir.path().join("out_a.tbl");
    let mut args_a = default_apply_args(bad_ivf, dir.path().join("missing.avds"), out_a.clone());
    args_a.export_table = Some(tbl_a.clone());
    assert!(run_av1_apply(&args_a, &globals).is_err());
    assert!(!out_a.exists());
    assert!(!dir.path().join("out_a.ivf.tmp").exists());
    assert!(!tbl_a.exists());

    let Some(valid_ivf) = ffmpeg_flat_av1_ivf(dir.path(), "valid.ivf", 64, 64, 16) else {
        return;
    };

    // (b) Display resolution mismatch fails cleanly without leaving temp files.
    let wrong_res_avds = dir.path().join("wrong_res.avds");
    write_minimal_avds(&wrong_res_avds, 128, 64, 16);
    let out_b = dir.path().join("out_b.ivf");
    let tbl_b = dir.path().join("out_b.tbl");
    let mut args_b = default_apply_args(valid_ivf.clone(), wrong_res_avds, out_b.clone());
    args_b.export_table = Some(tbl_b.clone());
    let err_b = run_av1_apply(&args_b, &globals).expect_err("resolution mismatch must fail");
    assert!(err_b.to_string().contains("resolution mismatch"), "got {err_b}");
    assert!(!out_b.exists());
    assert!(!dir.path().join("out_b.ivf.tmp").exists());
    assert!(!tbl_b.exists());

    // (c) Frame count mismatch fails cleanly without leaving temp files.
    let wrong_cnt_avds = dir.path().join("wrong_cnt.avds");
    write_minimal_avds(&wrong_cnt_avds, 64, 64, 24);
    let out_c = dir.path().join("out_c.ivf");
    let args_c = default_apply_args(valid_ivf, wrong_cnt_avds, out_c.clone());
    let err_c = run_av1_apply(&args_c, &globals).expect_err("frame count mismatch must fail");
    assert!(err_c.to_string().contains("frame count mismatch"), "got {err_c}");
    assert!(!out_c.exists());
    assert!(!dir.path().join("out_c.ivf.tmp").exists());
}

#[test]
fn strength_zero_writes_apply_grain_zero_ivf_and_zero_table_without_gpu_loop() {
    let dir = tempfile::tempdir().expect("tempdir");
    let Some(clean_ivf) = ffmpeg_flat_av1_ivf(dir.path(), "clean.ivf", 64, 64, 16) else {
        return;
    };
    let avds = dir.path().join("src.avds");
    write_minimal_avds(&avds, 64, 64, 16);

    let out_ivf = dir.path().join("out.ivf");
    let out_tbl = dir.path().join("out.tbl");
    let mut args = default_apply_args(clean_ivf.clone(), avds, out_ivf.clone());
    args.fit.strength = 0.0;
    args.fit.planes = vec![GrainPlane::Luma];
    args.passes = 3;
    args.export_table = Some(out_tbl.clone());

    run_av1_apply(&args, &test_globals()).expect("strength 0 apply succeeds");

    let (mut orig_reader, orig_info) =
        open_bestsource(&clean_ivf, IndexCache::Disabled, false).expect("orig opens");
    let (mut out_reader, out_info) =
        open_bestsource(&out_ivf, IndexCache::Disabled, false).expect("out opens");
    for frame_idx in 0..16 {
        let orig_planes = orig_reader
            .read_planes_at(frame_idx, orig_info.layout)
            .expect("orig decodes");
        let out_planes = out_reader
            .read_planes_at(frame_idx, out_info.layout)
            .expect("out decodes");
        assert_eq!(orig_planes.y, out_planes.y);
        assert_eq!(orig_planes.u, out_planes.u);
        assert_eq!(orig_planes.v, out_planes.v);
    }

    let table = std::fs::read_to_string(&out_tbl).expect("table reads");
    assert!(table.starts_with("filmgrn1\n"));
    for line in table.lines().filter(|line| line.starts_with("\tsY ")) {
        let vals: Vec<&str> = line.split_whitespace().skip(2).collect();
        assert!(
            vals.iter().skip(1).step_by(2).all(|&val| val == "0"),
            "got {line}"
        );
    }
}

#[test]
fn passes_zero_applies_safeguarded_open_loop_and_exports_matching_table() {
    let dir = tempfile::tempdir().expect("tempdir");
    let Some(clean_ivf) = ffmpeg_flat_av1_ivf(dir.path(), "clean.ivf", 64, 64, 16) else {
        return;
    };
    let avds = dir.path().join("src.avds");
    write_minimal_avds(&avds, 64, 64, 16);

    let out_ivf = dir.path().join("out.ivf");
    let out_tbl = dir.path().join("out.tbl");
    let mut args = default_apply_args(clean_ivf, avds, out_ivf.clone());
    args.passes = 0;
    args.fit.planes = vec![GrainPlane::Luma];
    args.export_table = Some(out_tbl.clone());

    run_av1_apply(&args, &test_globals()).expect("passes 0 apply succeeds");

    let (mut reader, info) = open_bestsource(&out_ivf, IndexCache::Disabled, false).expect("out opens");
    let frame = reader.read_planes_at(0, info.layout).expect("frame decodes");
    let std = plane_std_u8(&frame.y);
    assert!(
        std > 2.0,
        "expected rendered FGS grain on flat frame, got std={std}"
    );

    let table = std::fs::read_to_string(&out_tbl).expect("table reads");
    assert!(table.contains("\nE "), "exported table must contain entries");
}

#[cfg(feature = "vulkan")]
#[test]
fn end_to_end_closed_loop_converges_total_grain_on_gpu() {
    let dir = tempfile::tempdir().expect("tempdir");
    let Some(clean_ivf) = ffmpeg_flat_av1_ivf(dir.path(), "clean.ivf", 192, 128, 48) else {
        return;
    };

    // Capture source.avds via nl4d on a 192x128 48-frame synthetic noisy clip.
    let avds_path = dir.path().join("source.avds");
    let clip = grainy_clip(48);
    let options = PlaneOptions {
        accelerators: vec![av_denoise::testing::test_accelerator()],
        device: av_denoise::testing::test_device(),
        intent: ChannelIntent::Luma,
        mode: DenoisingMode::Temporal { radius: 1 },
        algorithm: Algorithm::Nl4d(Nl4dOptions {
            grain_data: true,
            ..Nl4dOptions::default()
        }),
        luma_strength: None,
        chroma_strength: None,
        luma_lambda_ht: None,
        chroma_lambda_ht: None,
        luma_sigma_scale: None,
        chroma_sigma_scale: None,
        luma_lambda_ht_scale: None,
        chroma_lambda_ht_scale: None,
        luma_wiener: None,
        chroma_wiener: None,
        luma_stabilize: None,
        chroma_stabilize: None,
        luma_stabilize_smoothing: None,
        chroma_stabilize_smoothing: None,
        tuning: TuningMode::Off,
        deterministic: false,
    };
    let opener = move || {
        let cursor = Cursor::new(clip);
        let reader: Box<dyn Read> = Box::new(cursor);
        open_y4m(reader)
    };
    let settings = RunSettings {
        workers: Some(1),
        frame_budget_bytes: Some(1 << 30),
        progress: ProgressVisibility::default(),
        avds: Some(avds_path.clone()),
        timing_report: false,
        shared_device: false,
    };
    run_with(&options, opener, settings, SharedBuffer::default()).expect("nl4d export-avds succeeds");

    let temp_root = dir.path().join("work_tmp");
    std::fs::create_dir_all(&temp_root).expect("temp root creates");

    let out_ivf = dir.path().join("converged.ivf");
    let out_tbl = dir.path().join("converged.tbl");
    let mut args = default_apply_args(clean_ivf, avds_path, out_ivf.clone());
    args.passes = 3;
    args.window_frames = 24;
    args.temp_dir = Some(temp_root.clone());
    args.export_table = Some(out_tbl.clone());
    args.fit.planes = vec![GrainPlane::Luma];

    run_av1_apply(&args, &test_globals()).expect("closed-loop av1-apply succeeds");

    let (mut reader, info) = open_bestsource(&out_ivf, IndexCache::Disabled, false).expect("out opens");
    for f in [0i64, 24, 47] {
        let frame = reader.read_planes_at(f, info.layout).expect("frame decodes");
        assert!(
            plane_std_u8(&frame.y) > 0.5,
            "frame {f} should carry synthesized grain"
        );
    }

    let table = std::fs::read_to_string(&out_tbl).expect("table reads");
    assert!(table.starts_with("filmgrn1\n"));
    assert!(table.contains("\nE "));

    // TempDir should have been removed cleanly.
    let leftover = std::fs::read_dir(&temp_root).expect("temp root lists").count();
    assert_eq!(leftover, 0, "temporary pass directory must be cleaned up");
}

fn write_avds_with_sigma(path: &Path, width: u32, height: u32, frames: u64, sigma_8bit: f32, scenes: u64) {
    let meta = AvdsMeta {
        writer: "av-denoise test".to_owned(),
        frame_rate: (25, 1),
        width,
        height,
        bit_depth: Some(8),
        subsampling: ChromaLayout::Yuv420,
        chroma_siting: ChromaSiting::Left,
        frames,
        planes_measured: PlanesMeasured::Luma,
    };
    let sigma_val = sigma_8bit / 255.0;
    let mut table = vec![0.0f32; 16 * 47];
    // Pick strength group matching sigma_val (group 10/11 covers ~3..6.35/255).
    let group_start = if sigma_8bit >= 4.24 { 11 * 47 } else { 10 * 47 };
    table[group_start] = sigma_val * sigma_val * 100_000.0;
    table[group_start + 46] = 100_000.0;
    let sigma = vec![sigma_val; 6];
    let scene_len = (frames / scenes.max(1)).max(1);
    let rows: Vec<AvdsFrame> = (0..frames)
        .map(|frame| {
            let scene = (frame / scene_len).min(scenes.saturating_sub(1));
            AvdsFrame {
                table: Some(table.clone()),
                frame_sigma: Some(sigma.clone()),
                ..AvdsFrame::unmeasured(frame, scene, frame == scene * scene_len)
            }
        })
        .collect();

    let file = File::create(path).expect("avds creates");
    write_avds(file, &meta, &rows).expect("avds writes");
}

fn inject_uniform_fgs(input: &Path, output: &Path, params: FilmGrainParams) {
    let index = scan_ivf(input).expect("scan input ivf");
    let map = FrameGrainMap::from_vec(vec![Some(params); index.display_frame_count() as usize]);
    let out = File::create(output).expect("create fgs ivf");
    rewrite_ivf(input, out, &index, &map).expect("rewrite ivf");
}

#[test]
fn direct_diff_matches_dav1d_injected_fgs_sigma_and_spectrum() {
    let dir = tempfile::tempdir().expect("tempdir");
    let Some(clean_ivf) = ffmpeg_flat_av1_ivf(dir.path(), "clean.ivf", 192, 128, 24) else {
        return;
    };

    let mut ar_coeffs = [0i8; 24];
    ar_coeffs[23] = 20;
    ar_coeffs[20] = 16;
    let params = FilmGrainParams {
        seed: 7391,
        ar_coeff_lag: 3,
        ar_shift: 7,
        scaling_shift: 9,
        grain_scale_shift: 0,
        overlap_flag: true,
        luma_points: vec![(0, 40), (64, 50), (128, 60), (192, 50), (255, 40)],
        luma_ar_coeffs: ar_coeffs.to_vec(),
        chroma: None,
    };
    let fgs_ivf = dir.path().join("fgs.ivf");
    inject_uniform_fgs(&clean_ivf, &fgs_ivf, params);

    let index = scan_ivf(&fgs_ivf).expect("scan fgs ivf");
    let (mut base_reader, base_info) =
        open_bestsource(&clean_ivf, IndexCache::Disabled, false).expect("open clean");
    let (mut fgs_reader, fgs_info) =
        open_bestsource(&fgs_ivf, IndexCache::Disabled, false).expect("open fgs");

    let format = DiffFrameFormat {
        width: base_info.layout.width,
        height: base_info.layout.height,
        depth: DiffBitDepth::Eight,
        full_range: index.sequence().color_range,
        measure_chroma: false,
    };
    let mut acc = DiffWindowAccumulator::new(0, format, DiffClipMargins::default());
    let mut std_sum = 0.0f64;

    for f in 0..24 {
        let base_p = base_reader
            .read_planes_at(f, base_info.layout)
            .expect("base frame");
        let fgs_p = fgs_reader.read_planes_at(f, fgs_info.layout).expect("fgs frame");
        std_sum += plane_std_u8(&fgs_p.y);
        acc.push_frame(
            &DiffFrameView {
                y: &base_p.y,
                chroma: None,
            },
            &DiffFrameView {
                y: &fgs_p.y,
                chroma: None,
            },
        )
        .expect("diff push");
    }

    let m = acc.finish();
    let dav1d_std = (std_sum / 24.0) / 255.0;
    let rel_err = (m.luma.frame_sigma - dav1d_std).abs() / dav1d_std;
    assert!(
        rel_err < 0.05,
        "direct-diff sigma {} vs dav1d std {} (rel_err={rel_err:.4})",
        m.luma.frame_sigma,
        dav1d_std
    );
    assert!(
        m.luma.autocov_pixels >= 50_000.0,
        "expected >= 50k autocov pixels, got {}",
        m.luma.autocov_pixels
    );
    assert!(m.luma.autocov[0].is_finite() && m.luma.autocov[0] > 0.0);
}

#[test]
fn preexisting_fgs_is_stripped_before_diff_measurement() {
    let dir = tempfile::tempdir().expect("tempdir");
    let Some(clean_ivf) = ffmpeg_flat_av1_ivf(dir.path(), "clean.ivf", 192, 128, 24) else {
        return;
    };

    // Pre-inject strong stale FGS (`scaling = 120` at shift 8).
    let stale_ivf = dir.path().join("stale.ivf");
    inject_uniform_fgs(
        &clean_ivf,
        &stale_ivf,
        FilmGrainParams {
            seed: 1234,
            ar_coeff_lag: 3,
            ar_shift: 7,
            scaling_shift: 8,
            grain_scale_shift: 0,
            overlap_flag: true,
            luma_points: vec![(0, 120), (64, 120), (128, 120), (192, 120), (255, 120)],
            luma_ar_coeffs: vec![0; 24],
            chroma: None,
        },
    );
    assert!(
        scan_ivf(&stale_ivf)
            .expect("scan stale")
            .sequence()
            .film_grain_params_present,
        "stale IVF must have film_grain_params_present = true"
    );

    let avds = dir.path().join("target.avds");
    write_avds_with_sigma(&avds, 192, 128, 24, 4.0, 1);

    // Run with --skip-base-scan.
    let out_skip = dir.path().join("out_skip.ivf");
    let mut args = default_apply_args(stale_ivf.clone(), avds.clone(), out_skip.clone());
    args.passes = 2;
    args.skip_base_scan = true;
    args.fit.planes = vec![GrainPlane::Luma];
    run_av1_apply(&args, &test_globals()).expect("skip-base-scan apply on stale IVF succeeds");

    let (mut reader, info) = open_bestsource(&out_skip, IndexCache::Disabled, false).expect("open out_skip");
    let frame = reader.read_planes_at(0, info.layout).expect("decode out_skip");
    let std_skip = plane_std_u8(&frame.y);
    assert!(
        (std_skip - 4.0).abs() <= 1.5,
        "skip-base-scan output std {std_skip:.2} should match target 4.0 ± 1.5 (not stale strong FGS)"
    );

    // Also verify default (non-skip) Pass 0 base scan strips stale FGS under vulkan.
    #[cfg(feature = "vulkan")]
    {
        let out_base = dir.path().join("out_base.ivf");
        let mut args_base = default_apply_args(stale_ivf, avds, out_base.clone());
        args_base.passes = 2;
        args_base.skip_base_scan = false;
        args_base.fit.planes = vec![GrainPlane::Luma];
        run_av1_apply(&args_base, &test_globals()).expect("base-scan apply on stale IVF succeeds");

        let (mut r2, i2) = open_bestsource(&out_base, IndexCache::Disabled, false).expect("open out_base");
        let f2 = r2.read_planes_at(0, i2.layout).expect("decode out_base");
        let std_base = plane_std_u8(&f2.y);
        assert!(
            (std_base - 4.0).abs() <= 1.5,
            "base-scan output std {std_base:.2} should match target 4.0 ± 1.5"
        );
    }
}

#[test]
fn skip_base_scan_converges_closed_loop_with_zero_nl4d() {
    let dir = tempfile::tempdir().expect("tempdir");
    let Some(clean_ivf) = ffmpeg_flat_av1_ivf(dir.path(), "clean.ivf", 192, 128, 24) else {
        return;
    };
    let avds = dir.path().join("target.avds");
    write_avds_with_sigma(&avds, 192, 128, 24, 6.0, 1);

    let out_ivf = dir.path().join("out.ivf");
    let out_tbl = dir.path().join("out.tbl");
    let mut args = default_apply_args(clean_ivf, avds, out_ivf.clone());
    args.passes = 2;
    args.skip_base_scan = true;
    args.fit.planes = vec![GrainPlane::Luma];
    args.export_table = Some(out_tbl.clone());

    run_av1_apply(&args, &test_globals()).expect("skip-base-scan closed-loop succeeds");

    let (mut reader, info) = open_bestsource(&out_ivf, IndexCache::Disabled, false).expect("open out");
    let mut std_sum = 0.0f64;
    for f in 0..8 {
        let frame = reader.read_planes_at(f, info.layout).expect("decode frame");
        std_sum += plane_std_u8(&frame.y);
    }
    let mean_std = std_sum / 8.0;
    assert!(
        (mean_std - 6.0).abs() / 6.0 < 0.20,
        "expected mean decoded grain std within 20% of 6.0, got {mean_std:.2}"
    );
    let table = std::fs::read_to_string(&out_tbl).expect("table reads");
    assert!(table.starts_with("filmgrn1\n") && table.contains("\nE "));
}

#[test]
fn base_cache_budget_zero_and_tiny_match_unbounded_cache_bit_identically() {
    let dir = tempfile::tempdir().expect("tempdir");
    let Some(clean_ivf) = ffmpeg_flat_av1_ivf(dir.path(), "clean.ivf", 192, 128, 48) else {
        return;
    };
    let avds = dir.path().join("two_scenes.avds");
    write_avds_with_sigma(&avds, 192, 128, 48, 6.0, 2);

    let mut outputs = Vec::new();
    let mut tables = Vec::new();
    for (label, budget) in [("zero", 0usize), ("tiny", 1usize), ("full", 256 * 1024 * 1024)] {
        let out_ivf = dir.path().join(format!("out_{label}.ivf"));
        let out_tbl = dir.path().join(format!("out_{label}.tbl"));
        let mut args = default_apply_args(clean_ivf.clone(), avds.clone(), out_ivf.clone());
        args.passes = 2;
        args.skip_base_scan = true;
        args.fit.planes = vec![GrainPlane::Luma];
        args.export_table = Some(out_tbl.clone());

        run_av1_apply_with_cache_budget(&args, &test_globals(), budget)
            .expect("apply with cache budget succeeds");
        outputs.push(std::fs::read(&out_ivf).expect("read out ivf"));
        tables.push(std::fs::read_to_string(&out_tbl).expect("read out tbl"));
    }

    assert_eq!(tables[0], tables[2], "budget=0 table must match full cache");
    assert_eq!(tables[1], tables[2], "budget=1 table must match full cache");
    assert_eq!(
        outputs[0], outputs[2],
        "budget=0 IVF must be bit-identical to full cache"
    );
    assert_eq!(
        outputs[1], outputs[2],
        "budget=1 IVF must be bit-identical to full cache"
    );
}

#[test]
fn empty_measurable_avds_skips_closed_loop_without_slicing_empty_base_ivf() {
    let dir = tempfile::tempdir().expect("tempdir");
    let Some(clean_ivf) = ffmpeg_flat_av1_ivf(dir.path(), "clean.ivf", 64, 64, 16) else {
        return;
    };

    // Give input IVF film_grain_params_present = true so an unguarded base.ivf slice would panic/fail.
    let fgs_ivf = dir.path().join("with_fgs.ivf");
    inject_uniform_fgs(
        &clean_ivf,
        &fgs_ivf,
        FilmGrainParams {
            seed: 42,
            ar_coeff_lag: 3,
            ar_shift: 7,
            scaling_shift: 9,
            grain_scale_shift: 0,
            overlap_flag: true,
            luma_points: vec![(0, 40), (64, 40), (128, 40), (192, 40), (255, 40)],
            luma_ar_coeffs: vec![0; 24],
            chroma: None,
        },
    );

    let avds = dir.path().join("empty_grain.avds");
    let meta = AvdsMeta {
        writer: "av-denoise test".to_owned(),
        frame_rate: (25, 1),
        width: 64,
        height: 64,
        bit_depth: Some(8),
        subsampling: ChromaLayout::Yuv420,
        chroma_siting: ChromaSiting::Left,
        frames: 16,
        planes_measured: PlanesMeasured::Luma,
    };
    let rows: Vec<AvdsFrame> = (0..16)
        .map(|frame| AvdsFrame {
            table: Some(vec![0.0; 16 * 47]),
            frame_sigma: Some(vec![0.0; 6]),
            ..AvdsFrame::unmeasured(frame, 0, frame == 0)
        })
        .collect();
    let file = File::create(&avds).expect("avds creates");
    write_avds(file, &meta, &rows).expect("avds writes");

    let out_ivf = dir.path().join("out.ivf");
    let mut args = default_apply_args(fgs_ivf, avds, out_ivf.clone());
    args.passes = 2;
    args.fit.planes = vec![GrainPlane::Luma];

    run_av1_apply(&args, &test_globals()).expect("empty measurable avds must skip closed-loop cleanly");
    assert!(out_ivf.exists());
}

#[test]
fn table_mode_applies_multi_entry_active_gap_and_reuse_spans() {
    let dir = tempfile::tempdir().expect("tempdir");
    let Some(clean_ivf) = ffmpeg_flat_av1_ivf(dir.path(), "clean.ivf", 64, 64, 16) else {
        return;
    };

    // Stream is 25 fps (400_000 ticks/frame):
    // frames 0..4 (0..1_600_000): active grain
    // frames 4..8 (1_600_000..3_200_000): explicit apply_grain = 0 gap
    // frames 8..16 (3_200_000..6_400_000): update_params = 0 with new seed
    let table_path = dir.path().join("grain.tbl");
    let table_text = "\
filmgrn1
E 0 1600000 1 11111 1
\tp 0 7 1 8 0 1 128 192 256 128 192 256
\tsY 2 0 100 255 100
\tsCb 0
\tsCr 0
\tcY
E 1600000 3200000 0 0 0
E 3200000 6400000 1 22222 0
";
    std::fs::write(&table_path, table_text).expect("write table");

    let out_ivf = dir.path().join("out.ivf");
    let args = table_apply_args(clean_ivf.clone(), table_path, out_ivf.clone(), None);
    run_av1_apply(&args, &test_globals()).expect("table mode apply succeeds");

    let out_index = scan_ivf(&out_ivf).expect("scan output IVF");
    assert!(out_index.sequence().film_grain_params_present);

    let (mut clean_reader, clean_info) =
        open_bestsource(&clean_ivf, IndexCache::Disabled, false).expect("open clean");
    let (mut out_reader, out_info) =
        open_bestsource(&out_ivf, IndexCache::Disabled, false).expect("open out");

    for frame_idx in 0..16i64 {
        let clean = clean_reader
            .read_planes_at(frame_idx, clean_info.layout)
            .expect("decode clean");
        let out = out_reader
            .read_planes_at(frame_idx, out_info.layout)
            .expect("decode out");

        if (4..8).contains(&frame_idx) {
            assert_eq!(out.y, clean.y, "gap frame {frame_idx} Y must match clean");
            assert_eq!(out.u, clean.u, "gap frame {frame_idx} U must match clean");
            assert_eq!(out.v, clean.v, "gap frame {frame_idx} V must match clean");
        } else {
            let std = plane_std_u8(&out.y);
            assert!(
                std > 2.0,
                "active frame {frame_idx} should carry synthesized grain (std={std:.2})"
            );
        }
    }
}

#[test]
fn table_mode_empty_table_strips_preexisting_fgs() {
    let dir = tempfile::tempdir().expect("tempdir");
    let Some(clean_ivf) = ffmpeg_flat_av1_ivf(dir.path(), "clean.ivf", 64, 64, 12) else {
        return;
    };

    let grainy_ivf = dir.path().join("grainy.ivf");
    inject_uniform_fgs(
        &clean_ivf,
        &grainy_ivf,
        FilmGrainParams {
            seed: 7391,
            ar_coeff_lag: 0,
            ar_shift: 7,
            scaling_shift: 8,
            grain_scale_shift: 1,
            overlap_flag: true,
            luma_points: vec![(0, 100), (255, 100)],
            luma_ar_coeffs: Vec::new(),
            chroma: None,
        },
    );

    let empty_table = dir.path().join("empty.tbl");
    std::fs::write(&empty_table, "filmgrn1\n").expect("write empty table");

    let stripped_ivf = dir.path().join("stripped.ivf");
    let args = table_apply_args(grainy_ivf, empty_table, stripped_ivf.clone(), None);
    run_av1_apply(&args, &test_globals()).expect("empty table strip succeeds");

    let (mut clean_reader, clean_info) =
        open_bestsource(&clean_ivf, IndexCache::Disabled, false).expect("open clean");
    let (mut stripped_reader, stripped_info) =
        open_bestsource(&stripped_ivf, IndexCache::Disabled, false).expect("open stripped");

    for frame_idx in 0..12i64 {
        let clean = clean_reader
            .read_planes_at(frame_idx, clean_info.layout)
            .expect("decode clean");
        let stripped = stripped_reader
            .read_planes_at(frame_idx, stripped_info.layout)
            .expect("decode stripped");
        assert_eq!(stripped.y, clean.y, "frame {frame_idx} Y must match clean");
        assert_eq!(stripped.u, clean.u, "frame {frame_idx} U must match clean");
        assert_eq!(stripped.v, clean.v, "frame {frame_idx} V must match clean");
    }
}

#[test]
fn table_mode_invalid_table_fails_fast_without_leaving_output_or_tmp_files() {
    let dir = tempfile::tempdir().expect("tempdir");
    let Some(clean_ivf) = ffmpeg_flat_av1_ivf(dir.path(), "clean.ivf", 64, 64, 8) else {
        return;
    };

    let bad_table = dir.path().join("bad.tbl");
    std::fs::write(&bad_table, "not_a_valid_header\n").expect("write bad table");

    let out_ivf = dir.path().join("out.ivf");
    let args = table_apply_args(clean_ivf, bad_table, out_ivf.clone(), None);
    let err = run_av1_apply(&args, &test_globals()).expect_err("invalid table must fail");
    assert!(err.to_string().contains("grain table"), "got {err}");
    assert!(!out_ivf.exists());
    assert!(!dir.path().join("out.ivf.tmp").exists());
}

#[test]
fn table_mode_fps_override_maps_ntsc_table_cleanly() {
    let dir = tempfile::tempdir().expect("tempdir");
    let Some(clean_ivf) = ffmpeg_flat_av1_ivf(dir.path(), "clean.ivf", 64, 64, 8) else {
        return;
    };

    // Authored at 24000/1001 (~417_083 ticks/frame): active on frames 0..4 (0..1_668_333).
    let table_path = dir.path().join("ntsc.tbl");
    let table_text = "\
filmgrn1
E 0 1668333 1 4242 1
\tp 0 7 1 8 0 1 128 192 256 128 192 256
\tsY 2 0 100 255 100
\tsCb 0
\tsCr 0
\tcY
";
    std::fs::write(&table_path, table_text).expect("write ntsc table");

    let out_ivf = dir.path().join("out_ntsc.ivf");
    let args = table_apply_args(
        clean_ivf.clone(),
        table_path,
        out_ivf.clone(),
        Some((24_000, 1_001)),
    );
    run_av1_apply(&args, &test_globals()).expect("fps override apply succeeds");

    let (mut clean_reader, clean_info) =
        open_bestsource(&clean_ivf, IndexCache::Disabled, false).expect("open clean");
    let (mut out_reader, out_info) =
        open_bestsource(&out_ivf, IndexCache::Disabled, false).expect("open out");

    for frame_idx in 0..8i64 {
        let clean = clean_reader
            .read_planes_at(frame_idx, clean_info.layout)
            .expect("decode clean");
        let out = out_reader
            .read_planes_at(frame_idx, out_info.layout)
            .expect("decode out");

        if frame_idx < 4 {
            assert!(plane_std_u8(&out.y) > 2.0, "frame {frame_idx} should be grainy");
        } else {
            assert_eq!(out.y, clean.y, "frame {frame_idx} should be clean");
        }
    }
}
