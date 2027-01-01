#![cfg(any(feature = "vulkan", feature = "metal"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::bail;
use av_denoise::avds::{AvdsMeta, FitOptions, PlanesMeasured, av1_table, read_avds, report_rows};
use av_denoise::{
    Algorithm,
    ChannelIntent,
    ChromaLayout,
    ChromaSiting,
    DenoisingMode,
    Depth,
    FrameLayout,
    Nl4dOptions,
    PlaneOptions,
    Planes,
    StabilizeStrength,
    Subsampling,
    TuningMode,
};
use av_denoise_vs::avds::AvdsConfig;
use av_denoise_vs::driver::{ClipShape, StreamDriver};
use tempfile::TempDir;

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;

fn layout() -> FrameLayout {
    FrameLayout {
        width: WIDTH,
        height: HEIGHT,
        subsampling: Subsampling::Yuv420,
        depth: Depth::Eight,
        chroma_siting: ChromaSiting::Left,
        full_range: false,
    }
}

fn nl4d_options(intent: ChannelIntent, stabilize: Option<StabilizeStrength>) -> PlaneOptions {
    PlaneOptions {
        accelerators: vec![av_denoise::testing::test_accelerator()],
        device: av_denoise::testing::test_device(),
        intent,
        mode: DenoisingMode::Temporal { radius: 2 },
        algorithm: Algorithm::Nl4d(Nl4dOptions {
            sigma: Some(3.0 / 255.0),
            grain_data: true,
            stabilize,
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
    }
}

fn meta_for(frame_layout: FrameLayout, intent: ChannelIntent) -> AvdsMeta {
    let planes_measured = match intent {
        ChannelIntent::Luma => PlanesMeasured::Luma,
        ChannelIntent::LumaChroma => PlanesMeasured::LumaChroma,
        ChannelIntent::Chroma => panic!("avds tests only use Luma or LumaChroma"),
    };

    AvdsMeta {
        writer: format!("av-denoise-vs {}", env!("CARGO_PKG_VERSION")),
        frame_rate: (24, 1),
        width: frame_layout.width,
        height: frame_layout.height,
        bit_depth: Some(frame_layout.depth.bits() as u32),
        subsampling: ChromaLayout::Yuv420,
        chroma_siting: frame_layout.chroma_siting,
        frames: 0,
        planes_measured,
    }
}

fn pseudo_random(mut state: u64) -> u64 {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    state
}

fn grained_plane(width: u32, height: u32, frame: usize, plane_seed: u64) -> Vec<u8> {
    let pixels = (width * height) as usize;
    let shift = frame as u32;

    (0..pixels)
        .map(|index| {
            let x = index as u32 % width;
            let y = index as u32 / width;
            let gradient = (x + shift + 2 * (y + shift)) % 150;
            let frame_salt = (frame as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let seed = (index as u64 + 1) ^ frame_salt ^ plane_seed;
            let grain = pseudo_random(seed) % 21;
            let value = 40 + gradient + grain as u32;
            value.min(235) as u8
        })
        .collect()
}

fn synthetic_clip(frame_layout: &FrameLayout, count: usize) -> Vec<Planes> {
    let (chroma_width, chroma_height) = frame_layout.chroma_dims();

    (0..count)
        .map(|frame| {
            let y_plane = grained_plane(frame_layout.width, frame_layout.height, frame, 1);
            let u_plane = grained_plane(chroma_width, chroma_height, frame, 2);
            let v_plane = grained_plane(chroma_width, chroma_height, frame, 3);

            Planes {
                y: y_plane,
                u: u_plane,
                v: v_plane,
            }
        })
        .collect()
}

fn driver_with_avds(
    options: &PlaneOptions,
    frame_layout: FrameLayout,
    frame_count: usize,
    path: PathBuf,
) -> StreamDriver {
    let meta = meta_for(frame_layout, options.intent);
    let shape = ClipShape {
        layout: frame_layout,
        frames: frame_count,
        threads: 1,
    };
    let config = AvdsConfig { path, meta };

    StreamDriver::new_with_avds(options, shape, Some(config)).expect("driver with avds builds")
}

fn request(driver: &StreamDriver, frames: &[Planes], n: usize) -> Planes {
    driver.register(n);
    let fetch = |index: usize| Ok(frames[index].clone());
    let rendered = driver.render(n, fetch);
    driver.finish(n);

    rendered.expect("frame renders")
}

fn dir_entries(dir: &Path) -> Vec<PathBuf> {
    fs::read_dir(dir)
        .expect("read_dir")
        .map(|entry| entry.expect("dir entry").path())
        .collect()
}

fn assert_valid_avds(
    path: &Path,
    expected_frames: usize,
    expected_planes: PlanesMeasured,
) -> (AvdsMeta, Vec<av_denoise::avds::AvdsFrame>) {
    let file = fs::File::open(path).expect("open persisted avds");
    let (meta, rows) = read_avds(file).expect("read_avds");

    assert_eq!(meta.frames, expected_frames as u64);
    assert_eq!(meta.planes_measured, expected_planes);
    assert_eq!(meta.frame_rate, (24, 1));
    assert_eq!(meta.width, WIDTH);
    assert_eq!(meta.height, HEIGHT);
    assert_eq!(meta.bit_depth, Some(8));
    assert_eq!(meta.subsampling, ChromaLayout::Yuv420);
    assert_eq!(meta.chroma_siting, ChromaSiting::Left);
    assert_eq!(rows.len(), expected_frames);

    let expect_chroma = expected_planes == PlanesMeasured::LumaChroma;
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row.frame, index as u64, "row {index} frame index");
        assert_eq!(row.scene, 0, "row {index} scene");
        assert_eq!(row.first_of_scene, index == 0, "row {index} first_of_scene");
        assert!(row.table.is_some(), "row {index} missing luma table");
        assert!(row.persistence.is_some(), "row {index} missing luma persistence");
        assert!(row.frame_sigma.is_some(), "row {index} missing luma sigma");
        assert_eq!(
            row.chroma_table.is_some(),
            expect_chroma,
            "row {index} chroma_table presence"
        );
        assert_eq!(
            row.chroma_sigma.is_some(),
            expect_chroma,
            "row {index} chroma_sigma presence"
        );
    }

    (meta, rows)
}

#[test]
fn complete_linear_render_luma_chroma_and_luma_persists_valid_avds() {
    let frame_layout = layout();
    let frame_count = 30;
    let frames = synthetic_clip(&frame_layout, frame_count);

    for (intent, expected_planes, filename) in [
        (
            ChannelIntent::LumaChroma,
            PlanesMeasured::LumaChroma,
            "lumachroma.avds",
        ),
        (ChannelIntent::Luma, PlanesMeasured::Luma, "luma.avds"),
    ] {
        let dir = TempDir::new().expect("tempdir");
        let target = dir.path().join(filename);
        let options = nl4d_options(intent, None);
        let driver = driver_with_avds(&options, frame_layout, frame_count, target.clone());

        for frame_index in 0..frame_count {
            let _ = request(&driver, &frames, frame_index);
        }

        assert!(
            target.exists(),
            "avds file must exist immediately upon final frame"
        );
        assert_eq!(dir_entries(dir.path()), vec![target.clone()]);

        let (meta, rows) = assert_valid_avds(&target, frame_count, expected_planes);
        let report = report_rows(rows.clone());
        assert_eq!(report.len(), frame_count, "report_rows count for {intent:?}");

        let mut fit_options = FitOptions::default();
        fit_options.chroma = intent == ChannelIntent::LumaChroma;
        let table = av1_table(&meta, rows, &fit_options).expect("av1_table synthesis succeeds");
        assert!(!table.text.is_empty(), "av1_table must produce grain table text");
        assert!(!table.runs.is_empty(), "av1_table must produce grain runs");
    }
}

#[test]
fn stabilised_render_persists_complete_ordered_avds() {
    let frame_layout = layout();
    let frame_count = 28;
    let frames = synthetic_clip(&frame_layout, frame_count);
    let dir = TempDir::new().expect("tempdir");
    let target = dir.path().join("stabilised.avds");
    let options = nl4d_options(ChannelIntent::LumaChroma, Some(StabilizeStrength::MEDIUM));
    let driver = driver_with_avds(&options, frame_layout, frame_count, target.clone());

    for frame_index in 0..frame_count {
        let _ = request(&driver, &frames, frame_index);
    }

    assert!(target.exists());
    assert_eq!(dir_entries(dir.path()), vec![target.clone()]);
    let _ = assert_valid_avds(&target, frame_count, PlanesMeasured::LumaChroma);
}

#[test]
fn reversed_shuffled_and_duplicate_requests_produce_deduplicated_avds() {
    let frame_layout = layout();
    let frame_count = 24;
    let frames = synthetic_clip(&frame_layout, frame_count);
    let dir = TempDir::new().expect("tempdir");
    let target = dir.path().join("shuffled.avds");
    let options = nl4d_options(ChannelIntent::LumaChroma, None);
    let driver = driver_with_avds(&options, frame_layout, frame_count, target.clone());

    // Shuffled with duplicates, followed by reverse sweep covering all frames.
    let order = [
        15_usize, 16, 15, 2, 0, 23, 22, 10, 10, 5, 19, 18, 17, 14, 13, 12, 11, 9, 8, 7, 6, 4, 3, 1, 20, 21,
    ];
    for &frame_index in &order {
        let _ = request(&driver, &frames, frame_index);
    }

    assert!(target.exists());
    assert_eq!(dir_entries(dir.path()), vec![target.clone()]);
    let _ = assert_valid_avds(&target, frame_count, PlanesMeasured::LumaChroma);
}

#[test]
fn short_clip_guards_early_drop_and_persists_on_reverse_completion() {
    let frame_layout = layout();
    let frame_count = 6;
    let frames = synthetic_clip(&frame_layout, frame_count);
    let options = nl4d_options(ChannelIntent::LumaChroma, None);

    // Early drop after frame 0 on a short clip must NOT persist.
    let early_dir = TempDir::new().expect("tempdir");
    let early_target = early_dir.path().join("short_early.avds");
    {
        let driver = driver_with_avds(&options, frame_layout, frame_count, early_target.clone());
        let _ = request(&driver, &frames, 0);
        assert!(
            !early_target.exists(),
            "short clip must not persist when only frame 0 was served"
        );
    }

    assert!(!early_target.exists());
    assert!(
        dir_entries(early_dir.path()).is_empty(),
        "dropping early must remove the temp file"
    );

    // Reverse completion on a short clip MUST persist a valid 6-frame file.
    let rev_dir = TempDir::new().expect("tempdir");
    let rev_target = rev_dir.path().join("short_reverse.avds");
    let driver = driver_with_avds(&options, frame_layout, frame_count, rev_target.clone());
    for frame_index in (0..frame_count).rev() {
        let _ = request(&driver, &frames, frame_index);
    }

    assert!(rev_target.exists());
    assert_eq!(dir_entries(rev_dir.path()), vec![rev_target.clone()]);
    let _ = assert_valid_avds(&rev_target, frame_count, PlanesMeasured::LumaChroma);
}

#[test]
fn early_drop_after_flush_cleans_up_temp_and_preserves_existing_file() {
    let frame_layout = layout();
    let frame_count = 40;
    let frames = synthetic_clip(&frame_layout, frame_count);
    let options = nl4d_options(ChannelIntent::Luma, None);

    let dir = TempDir::new().expect("tempdir");
    let target = dir.path().join("existing.avds");
    fs::write(&target, b"keep-me-intact").expect("seed pre-existing file");

    {
        let driver = driver_with_avds(&options, frame_layout, frame_count, target.clone());
        for frame_index in 0..30 {
            let _ = request(&driver, &frames, frame_index);
        }
    }

    assert_eq!(
        fs::read(&target).expect("read existing file"),
        b"keep-me-intact",
        "pre-existing destination file must remain untouched on early drop"
    );
    assert_eq!(
        dir_entries(dir.path()),
        vec![target],
        "temp file must be removed on early drop"
    );
}

#[test]
fn post_completion_requests_succeed_without_corrupting_avds() {
    let frame_layout = layout();
    let frame_count = 16;
    let frames = synthetic_clip(&frame_layout, frame_count);
    let dir = TempDir::new().expect("tempdir");
    let target = dir.path().join("complete.avds");
    let options = nl4d_options(ChannelIntent::LumaChroma, None);
    let driver = driver_with_avds(&options, frame_layout, frame_count, target.clone());

    for frame_index in 0..frame_count {
        let _ = request(&driver, &frames, frame_index);
    }

    let persisted_bytes = fs::read(&target).expect("read persisted avds");

    // Scrubbing after completion must succeed and leave the persisted file untouched.
    for frame_index in [0, 8, 15, 3, 12] {
        let _ = request(&driver, &frames, frame_index);
    }

    assert_eq!(
        fs::read(&target).expect("re-read persisted avds"),
        persisted_bytes,
        "post-completion scrubbing must not modify the persisted avds file"
    );
    assert_eq!(dir_entries(dir.path()), vec![target]);
}

#[test]
fn fetch_error_recovery_rescues_chunks_and_abort_cleans_up() {
    let frame_layout = layout();
    let frame_count = 24;
    let frames = synthetic_clip(&frame_layout, frame_count);
    let options = nl4d_options(ChannelIntent::LumaChroma, None);

    // Recoverable fetch error mid-render: earlier served frames' GPU chunks are rescued.
    let recover_dir = TempDir::new().expect("tempdir");
    let recover_target = recover_dir.path().join("recovered.avds");
    let driver = driver_with_avds(&options, frame_layout, frame_count, recover_target.clone());

    for frame_index in 0..6 {
        let _ = request(&driver, &frames, frame_index);
    }

    let fail_once = AtomicBool::new(true);
    let recover_fail_frame = 6 + av_denoise::MAX_PENDING;
    driver.register(recover_fail_frame);
    let err_result = driver.render(recover_fail_frame, |index| {
        if fail_once.swap(false, Ordering::SeqCst) {
            bail!("synthetic upstream fetch failure at {index}");
        }

        Ok(frames[index].clone())
    });
    driver.finish(recover_fail_frame);
    assert!(err_result.is_err(), "injected fetch error must surface");

    for frame_index in 6..frame_count {
        let _ = request(&driver, &frames, frame_index);
    }

    assert!(
        recover_target.exists(),
        "recovered render must persist valid avds"
    );
    assert_eq!(dir_entries(recover_dir.path()), vec![recover_target.clone()]);
    let _ = assert_valid_avds(&recover_target, frame_count, PlanesMeasured::LumaChroma);

    // Unrecovered fetch error followed by drop: temp file is cleaned up, destination absent.
    let abort_dir = TempDir::new().expect("tempdir");
    let abort_target = abort_dir.path().join("aborted.avds");
    {
        let abort_driver = driver_with_avds(&options, frame_layout, frame_count, abort_target.clone());
        let _ = request(&abort_driver, &frames, 0);

        // Request past the `lead` buffer so the driver must fetch new source frames.
        let fail_frame = 2 + av_denoise::MAX_PENDING;
        abort_driver.register(fail_frame);
        let failed = abort_driver.render(fail_frame, |_| bail!("fatal upstream fetch failure"));
        abort_driver.finish(fail_frame);
        assert!(failed.is_err());
    }

    assert!(!abort_target.exists());
    assert!(
        dir_entries(abort_dir.path()).is_empty(),
        "dropping after fetch error must leave no stray temp files"
    );
}
