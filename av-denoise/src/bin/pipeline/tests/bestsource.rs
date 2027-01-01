use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use av_decoders::Rational32;
use av_denoise::ChromaSiting;
use av1_fgs::{
    ChromaGrainParams,
    FilmGrainParams,
    FrameGrainMap,
    rewrite_ivf,
    scan_ivf,
    slice_and_rewrite_ivf,
};
use avtbx_bestsource::IndexCache;

use super::{ffmpeg_clip, silent_wav};
use crate::pipeline::bestsource::{open_bestsource, pixel_aspect_from_sar};
use crate::pipeline::convert::{planes_from_v_frame_u8, planes_from_v_frame_u16};
use crate::pipeline::scenes::SceneSplitter;

fn open_error(path: &Path) -> String {
    let result = open_bestsource(path, IndexCache::Disabled, false);
    let Err(error) = result else {
        panic!("{} must be rejected", path.display());
    };

    error.to_string()
}

#[test]
fn a_left_sited_file_reports_left() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let extra = ["-chroma_sample_location", "left"];
    let Some(path) = ffmpeg_clip(directory.path(), "left.mkv", "64x48", "yuv420p", &extra) else {
        return;
    };

    let (_, info) = open_bestsource(&path, IndexCache::Disabled, false).expect("the clip opens");

    assert_eq!(info.layout.chroma_siting, ChromaSiting::Left);
}

#[test]
fn a_centre_sited_file_reports_centre() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let extra = ["-chroma_sample_location", "center"];
    let Some(path) = ffmpeg_clip(directory.path(), "centre.mkv", "64x48", "yuv420p", &extra) else {
        return;
    };

    let (_, info) = open_bestsource(&path, IndexCache::Disabled, false).expect("the clip opens");

    assert_eq!(info.layout.chroma_siting, ChromaSiting::Center);
}

#[test]
fn a_file_takes_its_container_frame_rate() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let extra = ["-r", "24000/1001"];
    let Some(path) = ffmpeg_clip(directory.path(), "ntsc.mkv", "64x48", "yuv420p", &extra) else {
        return;
    };

    let (_, info) = open_bestsource(&path, IndexCache::Disabled, false).expect("the clip opens");

    assert_eq!(info.details.frame_rate, Rational32::new(24000, 1001));
}

#[test]
fn estimated_frames_is_the_source_frame_count() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(path) = ffmpeg_clip(directory.path(), "ten.mkv", "64x48", "yuv420p", &[]) else {
        return;
    };

    let (_, info) = open_bestsource(&path, IndexCache::Disabled, false).expect("the clip opens");

    assert_eq!(info.estimated_frames, Some(10));
}

#[test]
fn reading_stops_after_the_last_frame() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(path) = ffmpeg_clip(directory.path(), "ten.mkv", "64x48", "yuv420p", &[]) else {
        return;
    };

    let (mut reader, _) = open_bestsource(&path, IndexCache::Disabled, false).expect("the clip opens");

    let mut count = 0;
    while let Some(frame) = reader.read_frame::<u8>() {
        frame.expect("the frame decodes");
        count += 1;
    }

    assert_eq!(count, 10);
}

#[test]
fn file_frames_pass_through_scene_detection() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(path) = ffmpeg_clip(directory.path(), "scenes.mkv", "64x48", "yuv420p", &[]) else {
        return;
    };

    let (mut reader, info) = open_bestsource(&path, IndexCache::Disabled, false).expect("the clip opens");
    let mut splitter = SceneSplitter::<u8>::new(&info.details);

    let mut released = 0;
    while let Some(frame) = reader.read_frame::<u8>() {
        let frame = frame.expect("the frame decodes");
        released += splitter.push(Arc::new(frame)).len();
    }
    released += splitter.finish().len();

    assert_eq!(released, 10);
}

#[test]
fn a_ten_bit_file_matches_ffmpeg_raw_bytes() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(path) = ffmpeg_clip(directory.path(), "ten-bit.mkv", "64x48", "yuv420p10le", &[]) else {
        return;
    };

    let raw = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-frames:v", "1", "-"])
        .output()
        .expect("ffmpeg runs");
    assert!(raw.status.success(), "ffmpeg must decode the clip");

    let (mut reader, info) = open_bestsource(&path, IndexCache::Disabled, false).expect("the clip opens");
    let frame = reader
        .read_frame::<u16>()
        .expect("the clip holds a frame")
        .expect("the frame decodes");
    let planes = planes_from_v_frame_u16(&frame, info.layout).expect("the frame matches its layout");

    let luma_bytes = 64 * 48 * 2;
    let chroma_bytes = 32 * 24 * 2;
    let (expected_y, rest) = raw.stdout.split_at(luma_bytes);
    let (expected_u, expected_v) = rest.split_at(chroma_bytes);

    assert_eq!(planes.y, expected_y);
    assert_eq!(planes.u, expected_u);
    assert_eq!(planes.v, expected_v);
}

#[test]
fn an_odd_width_420_file_is_rejected() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(path) = ffmpeg_clip(
        directory.path(),
        "odd.mkv",
        "96x64",
        "yuv420p",
        &["-vf", "scale=65:48"],
    ) else {
        return;
    };

    let message = open_error(&path);

    assert!(message.contains("subsampling"), "got {message}");
}

#[test]
fn a_gray_file_is_rejected() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(path) = ffmpeg_clip(directory.path(), "gray.mkv", "64x48", "gray", &[]) else {
        return;
    };

    let message = open_error(&path);

    assert!(!message.is_empty());
}

#[test]
fn an_alpha_file_is_rejected() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(path) = ffmpeg_clip(directory.path(), "alpha.mkv", "64x48", "yuva420p", &[]) else {
        return;
    };

    let message = open_error(&path);

    assert!(message.contains("alpha"), "got {message}");
}

#[test]
fn an_rgb_file_is_rejected() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(path) = ffmpeg_clip(directory.path(), "rgb.mkv", "64x48", "gbrp", &[]) else {
        return;
    };

    let message = open_error(&path);

    assert!(!message.is_empty());
}

#[test]
fn a_file_with_no_video_track_is_an_error() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let audio_only = directory.path().join("silence.wav");
    let wav = silent_wav();
    std::fs::write(&audio_only, wav).expect("the WAV file writes");

    let message = open_error(&audio_only);

    assert!(!message.is_empty());
}

#[cfg(unix)]
#[test]
fn a_non_utf8_path_is_an_error() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let name = OsStr::from_bytes(b"\xff.mkv");
    let path = Path::new(name);

    let message = open_error(path);

    assert!(message.contains("utf-8"), "got {message}");
}

#[cfg(unix)]
#[test]
fn a_read_only_source_directory_still_opens() {
    use std::os::unix::fs::PermissionsExt;

    let build_directory = tempfile::tempdir().expect("a temporary directory");
    let Some(clip) = ffmpeg_clip(build_directory.path(), "ten.mkv", "64x48", "yuv420p", &[]) else {
        return;
    };

    let read_only = tempfile::tempdir().expect("a temporary directory");
    let path = read_only.path().join("ten.mkv");
    std::fs::copy(&clip, &path).expect("the clip copies");
    let permissions = std::fs::Permissions::from_mode(0o555);
    std::fs::set_permissions(read_only.path(), permissions).expect("the directory locks");

    let result = open_bestsource(&path, IndexCache::BesideSource, false);

    let restored = std::fs::Permissions::from_mode(0o755);
    std::fs::set_permissions(read_only.path(), restored).expect("the directory unlocks");
    if let Err(error) = result {
        panic!("a read-only directory must still open: {error}");
    }
}

#[test]
fn the_sar_becomes_the_pixel_aspect() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(path) = ffmpeg_clip(
        directory.path(),
        "sar.mkv",
        "64x48",
        "yuv420p",
        &["-vf", "setsar=4/3"],
    ) else {
        return;
    };

    let (_, info) = open_bestsource(&path, IndexCache::Disabled, false).expect("the clip opens");

    let aspect = info.pixel_aspect.expect("the clip declares a SAR");

    assert_eq!((aspect.num, aspect.den), (4, 3));
}

#[test]
fn a_full_range_file_is_tagged_and_read_as_full_range() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(path) = ffmpeg_clip(
        directory.path(),
        "full.mkv",
        "64x48",
        "yuv420p",
        &["-color_range", "pc"],
    ) else {
        return;
    };

    let (_, info) = open_bestsource(&path, IndexCache::Disabled, false).expect("the clip opens");

    let tags: Vec<&[u8]> = info
        .vendor_extensions
        .iter()
        .map(|extension| extension.value())
        .collect();

    assert_eq!(tags, vec![b"COLORRANGE=FULL".as_slice()]);
    assert!(info.layout.full_range);
}

#[test]
fn a_positive_sar_becomes_the_pixel_aspect() {
    let aspect = pixel_aspect_from_sar(32, 27).expect("32:27 is a valid SAR");

    assert_eq!((aspect.num, aspect.den), (32, 27));
}

#[test]
fn an_unset_or_invalid_sar_gives_no_pixel_aspect() {
    for (numerator, denominator) in [(0, 0), (0, 1), (1, 0), (-4, 3)] {
        let aspect = pixel_aspect_from_sar(numerator, denominator);

        assert!(aspect.is_none(), "SAR {numerator}:{denominator} must give none");
    }
}

fn bsindex_files(directory: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(directory).expect("the directory lists");

    entries
        .map(|entry| entry.expect("an entry reads").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "bsindex"))
        .collect()
}

#[test]
fn an_index_is_written_beside_the_source() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(path) = ffmpeg_clip(directory.path(), "ten.mkv", "64x48", "yuv420p", &[]) else {
        return;
    };

    let opened = open_bestsource(&path, IndexCache::BesideSource, false).expect("the clip opens");

    assert!(!bsindex_files(directory.path()).is_empty());
    drop(opened);
}

#[test]
fn no_index_is_written_when_disabled() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(path) = ffmpeg_clip(directory.path(), "ten.mkv", "64x48", "yuv420p", &[]) else {
        return;
    };

    let opened = open_bestsource(&path, IndexCache::Disabled, false).expect("the clip opens");

    let entries = std::fs::read_dir(directory.path())
        .expect("the directory lists")
        .count();
    assert_eq!(entries, 1);
    drop(opened);
}

#[test]
fn a_replaced_source_is_reindexed() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(first) = ffmpeg_clip(directory.path(), "first.mkv", "64x48", "yuv420p", &[]) else {
        return;
    };

    let Some(second) = ffmpeg_clip(
        directory.path(),
        "second.mkv",
        "64x48",
        "yuv420p",
        &["-frames:v", "20"],
    ) else {
        return;
    };

    let path = directory.path().join("clip.mkv");
    std::fs::copy(&first, &path).expect("the first clip copies");

    let (_, first_info) = open_bestsource(&path, IndexCache::BesideSource, false).expect("the clip opens");
    assert_eq!(first_info.estimated_frames, Some(10));

    std::fs::copy(&second, &path).expect("the second clip replaces the first");
    let (_, second_info) = open_bestsource(&path, IndexCache::BesideSource, false).expect("the clip reopens");

    assert_eq!(second_info.estimated_frames, Some(20));
}

#[test]
fn read_planes_at_decodes_random_access_frames_for_8bit_and_10bit() {
    let directory = tempfile::tempdir().expect("a temporary directory");

    if let Some(path8) = ffmpeg_clip(directory.path(), "ra8.mkv", "64x48", "yuv420p", &[]) {
        let (mut seq, info) = open_bestsource(&path8, IndexCache::Disabled, false).expect("8-bit opens");
        let mut expected = Vec::new();
        while let Some(frame) = seq.read_frame::<u8>() {
            let frame = frame.expect("sequential 8-bit frame decodes");
            expected.push(planes_from_v_frame_u8(&frame, info.layout).expect("8-bit planes convert"));
        }

        let (mut ra, _) = open_bestsource(&path8, IndexCache::Disabled, false).expect("8-bit reopens");
        for idx in [5i64, 0, 9] {
            let planes = ra
                .read_planes_at(idx, info.layout)
                .expect("random-access 8-bit frame decodes");
            assert_eq!(planes.y, expected[idx as usize].y);
            assert_eq!(planes.u, expected[idx as usize].u);
            assert_eq!(planes.v, expected[idx as usize].v);
        }

        assert!(ra.read_planes_at(-1, info.layout).is_err());
        assert!(ra.read_planes_at(10, info.layout).is_err());
    }

    if let Some(path10) = ffmpeg_clip(directory.path(), "ra10.mkv", "64x48", "yuv420p10le", &[]) {
        let (mut seq, info) = open_bestsource(&path10, IndexCache::Disabled, false).expect("10-bit opens");
        let mut expected = Vec::new();
        while let Some(frame) = seq.read_frame::<u16>() {
            let frame = frame.expect("sequential 10-bit frame decodes");
            expected.push(planes_from_v_frame_u16(&frame, info.layout).expect("10-bit planes convert"));
        }

        let (mut ra, _) = open_bestsource(&path10, IndexCache::Disabled, false).expect("10-bit reopens");
        for idx in [5i64, 0, 9] {
            let planes = ra
                .read_planes_at(idx, info.layout)
                .expect("random-access 10-bit frame decodes");
            assert_eq!(planes.y, expected[idx as usize].y);
            assert_eq!(planes.u, expected[idx as usize].u);
            assert_eq!(planes.v, expected[idx as usize].v);
        }
    }
}

#[test]
fn read_planes_at_matches_decode_frame_to_planes_and_rejects_mismatched_layout() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(path10) = ffmpeg_clip(directory.path(), "ra10_mismatch.mkv", "64x48", "yuv420p10le", &[]) else {
        return;
    };

    let (mut seq, info) = open_bestsource(&path10, IndexCache::Disabled, false).expect("10-bit opens");
    let frame0 = seq
        .read_frame::<u16>()
        .expect("frame 0 exists")
        .expect("frame 0 decodes");
    let expected = planes_from_v_frame_u16(&frame0, info.layout).expect("frame 0 converts");

    let (mut ra, _) = open_bestsource(&path10, IndexCache::Disabled, false).expect("10-bit reopens");
    let actual = ra
        .read_planes_at(0, info.layout)
        .expect("random-access frame 0 decodes");
    assert_eq!(actual.y, expected.y, "luma plane mismatch");
    assert_eq!(actual.u, expected.u, "u plane mismatch");
    assert_eq!(actual.v, expected.v, "v plane mismatch");

    let mut wrong_layout = info.layout;
    wrong_layout.depth = av_denoise::Depth::Eight;
    let err = ra
        .read_planes_at(0, wrong_layout)
        .expect_err("mismatched 8-bit layout on 10-bit track must error");
    assert!(
        err.to_string().contains('y'),
        "expected plane length mismatch error, got {err}"
    );
}

/// Encodes a flat mid-grey 64x64 8-bit 4:2:0 16-frame 2-GOP AV1 IVF without film grain.
fn ffmpeg_flat_av1_ivf(directory: &Path, name: &str) -> Option<PathBuf> {
    let path = directory.join(name);
    for (encoder, extra) in [
        ("libsvtav1", &["-g", "8", "-svtav1-params", "film-grain=0"][..]),
        ("libaom-av1", &["-g", "8", "-cpu-used", "8"][..]),
    ] {
        let status = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=#808080:size=64x64:rate=25",
                "-frames:v",
                "16",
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
fn dav1d_renders_av1_fgs_injected_grain_and_strip_restores_bit_exact_pixels() {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let Some(clean_ivf) = ffmpeg_flat_av1_ivf(directory.path(), "clean.ivf") else {
        return;
    };

    let index = scan_ivf(&clean_ivf).expect("clean IVF scans");
    assert_eq!(index.display_frame_count(), 16);
    assert!(!index.sequence().film_grain_params_present);

    let (mut clean_reader, clean_info) =
        open_bestsource(&clean_ivf, IndexCache::Disabled, false).expect("clean IVF opens");
    let clean_frames: Vec<_> = (0..16)
        .map(|frame_idx| {
            clean_reader
                .read_planes_at(frame_idx, clean_info.layout)
                .expect("clean frame decodes")
        })
        .collect();
    assert!(plane_std_u8(&clean_frames[0].y) < 0.5, "source should be flat");

    // Inject non-zero luma + chroma FGS with grain_scale_shift = 1.
    let active_params = FilmGrainParams {
        seed: 7391,
        ar_coeff_lag: 3,
        ar_shift: 8,
        scaling_shift: 8,
        grain_scale_shift: 1,
        overlap_flag: true,
        luma_points: vec![(0, 128), (64, 128), (128, 128), (192, 128), (255, 128)],
        luma_ar_coeffs: vec![0; 24],
        chroma: Some(ChromaGrainParams {
            chroma_scaling_from_luma: false,
            cb_points: vec![(0, 128), (64, 128), (128, 128), (192, 128), (255, 128)],
            cr_points: vec![(0, 128), (64, 128), (128, 128), (192, 128), (255, 128)],
            cb_ar_coeffs: vec![0; 25],
            cr_ar_coeffs: vec![0; 25],
            cb_mult: ChromaGrainParams::DEFAULT_MULT,
            cb_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cb_offset: ChromaGrainParams::DEFAULT_OFFSET,
            cr_mult: ChromaGrainParams::DEFAULT_MULT,
            cr_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cr_offset: ChromaGrainParams::DEFAULT_OFFSET,
        }),
    };
    let active_map = FrameGrainMap::from_vec(vec![Some(active_params); 16]);
    let grainy_ivf = directory.path().join("grainy.ivf");
    let out = File::create(&grainy_ivf).expect("grainy IVF creates");
    rewrite_ivf(&clean_ivf, out, &index, &active_map).expect("rewrite_ivf succeeds");

    let (mut grainy_reader, grainy_info) =
        open_bestsource(&grainy_ivf, IndexCache::Disabled, false).expect("grainy IVF opens");
    let grainy_frames: Vec<_> = (0..16)
        .map(|frame_idx| {
            grainy_reader
                .read_planes_at(frame_idx, grainy_info.layout)
                .expect("grainy frame decodes")
        })
        .collect();
    // At grain_scale_shift=1, template std ~16.0, scaling=128 at shift=8 -> target std ~8.0.
    let expected_std = 8.0;
    for (idx, frame) in grainy_frames.iter().enumerate() {
        let std = plane_std_u8(&frame.y);
        assert!(
            (std - expected_std).abs() <= 0.35 * expected_std,
            "frame {idx}: expected luma std near {expected_std}, got {std}"
        );
    }

    // 4:2:0 zero-luma + active-chroma must keep num_y_points = 5 and render chroma only.
    let chroma_only_params = FilmGrainParams {
        seed: 7391,
        ar_coeff_lag: 3,
        ar_shift: 8,
        scaling_shift: 8,
        grain_scale_shift: 1,
        overlap_flag: true,
        luma_points: vec![(0, 0), (64, 0), (128, 0), (192, 0), (255, 0)],
        luma_ar_coeffs: vec![0; 24],
        chroma: Some(ChromaGrainParams {
            chroma_scaling_from_luma: false,
            cb_points: vec![(0, 128), (64, 128), (128, 128), (192, 128), (255, 128)],
            cr_points: vec![(0, 128), (64, 128), (128, 128), (192, 128), (255, 128)],
            cb_ar_coeffs: vec![0; 25],
            cr_ar_coeffs: vec![0; 25],
            cb_mult: ChromaGrainParams::DEFAULT_MULT,
            cb_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cb_offset: ChromaGrainParams::DEFAULT_OFFSET,
            cr_mult: ChromaGrainParams::DEFAULT_MULT,
            cr_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cr_offset: ChromaGrainParams::DEFAULT_OFFSET,
        }),
    };
    let chroma_only_map = FrameGrainMap::from_vec(vec![Some(chroma_only_params); 16]);
    let chroma_only_ivf = directory.path().join("chroma_only.ivf");
    let out = File::create(&chroma_only_ivf).expect("chroma-only IVF creates");
    rewrite_ivf(&clean_ivf, out, &index, &chroma_only_map).expect("chroma-only rewrite succeeds");

    let (mut co_reader, co_info) =
        open_bestsource(&chroma_only_ivf, IndexCache::Disabled, false).expect("chroma-only IVF opens");
    let co_frame = co_reader
        .read_planes_at(0, co_info.layout)
        .expect("chroma-only frame decodes");
    assert_eq!(
        co_frame.y, clean_frames[0].y,
        "zero-luma scaling must leave luma untouched"
    );
    assert!(plane_std_u8(&co_frame.u) > 1.0, "Cb grain must be rendered");
    assert!(plane_std_u8(&co_frame.v) > 1.0, "Cr grain must be rendered");

    // Re-stripping with apply_grain = 0 restores bit-identical pixels to original clean IVF.
    let grainy_index = scan_ivf(&grainy_ivf).expect("grainy IVF scans");
    assert!(grainy_index.sequence().film_grain_params_present);
    let stripped_ivf = directory.path().join("stripped.ivf");
    let empty_map = FrameGrainMap::new(16);
    let out = File::create(&stripped_ivf).expect("stripped IVF creates");
    rewrite_ivf(&grainy_ivf, out, &grainy_index, &empty_map).expect("strip rewrite succeeds");

    let (mut stripped_reader, stripped_info) =
        open_bestsource(&stripped_ivf, IndexCache::Disabled, false).expect("stripped IVF opens");
    for (idx, clean) in clean_frames.iter().enumerate() {
        let stripped = stripped_reader
            .read_planes_at(idx as i64, stripped_info.layout)
            .expect("stripped frame decodes");
        assert_eq!(stripped.y, clean.y, "frame {idx} Y mismatch after strip");
        assert_eq!(stripped.u, clean.u, "frame {idx} U mismatch after strip");
        assert_eq!(stripped.v, clean.v, "frame {idx} V mismatch after strip");
    }

    // Closed-GOP slice_and_rewrite_ivf decodes bit-identically to the full rewritten IVF.
    let sliced_ivf = directory.path().join("sliced.ivf");
    let out = File::create(&sliced_ivf).expect("sliced IVF creates");
    let (_, sliced_map) = slice_and_rewrite_ivf(
        &clean_ivf,
        out,
        &index,
        std::slice::from_ref(&(8..=15)),
        &active_map,
    )
    .expect("slice_and_rewrite_ivf succeeds");
    let range = &sliced_map.window_ranges[0];
    let (mut sliced_reader, sliced_info) =
        open_bestsource(&sliced_ivf, IndexCache::Disabled, false).expect("sliced IVF opens");
    for (offset, sliced_idx) in (*range.start()..=*range.end()).enumerate() {
        let sliced = sliced_reader
            .read_planes_at(sliced_idx as i64, sliced_info.layout)
            .expect("sliced frame decodes");
        let full = &grainy_frames[8 + offset];
        assert_eq!(sliced.y, full.y, "sliced frame {offset} Y mismatch");
        assert_eq!(sliced.u, full.u, "sliced frame {offset} U mismatch");
        assert_eq!(sliced.v, full.v, "sliced frame {offset} V mismatch");
    }
}
