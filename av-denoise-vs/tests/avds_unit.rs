use std::fs;
use std::path::{Path, PathBuf};

use av_denoise::avds::{AvdsMeta, PlanesMeasured, read_avds};
use av_denoise::{ChromaLayout, ChromaSiting, GrainChunk, IndexedGrainChunk, IndexedGrainChunks};
use av_denoise_vs::avds::{AvdsCollector, validate_avds_path};
use tempfile::TempDir;

const FRAME_TABLE_LEN: usize = 752;
const FRAME_RECORD_LEN: usize = 24;
const LUMA_SIGMA_LEN: usize = 6;
const FRAME_REMOVED_LEN: usize = 48;
const CHROMA_TABLE_LEN: usize = 2 * FRAME_TABLE_LEN;
const CHROMA_RECORD_LEN: usize = 6;
const CHROMA_SIGMA_LEN: usize = 12;
const CHROMA_REMOVED_LEN: usize = 2 * FRAME_REMOVED_LEN;

fn sample_meta(planes_measured: PlanesMeasured) -> AvdsMeta {
    AvdsMeta {
        writer: "av-denoise-vs test".to_string(),
        frame_rate: (24, 1),
        width: 96,
        height: 64,
        bit_depth: Some(8),
        subsampling: ChromaLayout::Yuv420,
        chroma_siting: ChromaSiting::Left,
        frames: 0,
        planes_measured,
    }
}

fn synthetic_luma_chunk(first_stream_frame: u32, frames: u32, tag: f32) -> IndexedGrainChunk {
    let count = frames as usize;
    let mut frame_sigma = Vec::with_capacity(count * LUMA_SIGMA_LEN);
    for slot in 0..count {
        let value = tag + slot as f32;
        frame_sigma.extend_from_slice(&[value; LUMA_SIGMA_LEN]);
    }

    IndexedGrainChunk {
        first_stream_frame,
        chunk: GrainChunk {
            frames,
            frame_tables: vec![tag; count * FRAME_TABLE_LEN],
            frame_records: vec![f64::from(tag); count * FRAME_RECORD_LEN],
            frame_sigma,
            frame_calm: vec![1.0; count],
            frame_removed: vec![tag; count * FRAME_REMOVED_LEN],
            frame_spatial_tables: vec![tag; count * FRAME_TABLE_LEN],
        },
    }
}

fn synthetic_chroma_chunk(first_stream_frame: u32, frames: u32, tag: f32) -> IndexedGrainChunk {
    let count = frames as usize;
    IndexedGrainChunk {
        first_stream_frame,
        chunk: GrainChunk {
            frames,
            frame_tables: vec![tag; count * CHROMA_TABLE_LEN],
            frame_records: vec![f64::from(tag); count * CHROMA_RECORD_LEN],
            frame_sigma: vec![tag; count * CHROMA_SIGMA_LEN],
            frame_calm: Vec::new(),
            frame_removed: vec![tag; count * CHROMA_REMOVED_LEN],
            frame_spatial_tables: vec![tag; count * CHROMA_TABLE_LEN],
        },
    }
}

fn synthetic_chunks(first_stream_frame: u32, frames: u32, tag: f32, with_chroma: bool) -> IndexedGrainChunks {
    let luma = vec![synthetic_luma_chunk(first_stream_frame, frames, tag)];
    let chroma = if with_chroma {
        vec![synthetic_chroma_chunk(first_stream_frame, frames, tag + 0.5)]
    } else {
        Vec::new()
    };

    IndexedGrainChunks { luma, chroma }
}

fn temp_entries(dir: &Path) -> Vec<PathBuf> {
    fs::read_dir(dir)
        .expect("read_dir")
        .map(|entry| entry.expect("dir entry").path())
        .collect()
}

#[test]
fn validate_avds_path_rejects_invalid_and_resolves_bare_filename() {
    let dir = TempDir::new().expect("tempdir");

    for bad in ["", "bad\0name.avds", "dir/", "dir/.", "/", ".", ".."] {
        let err = validate_avds_path(Path::new(bad)).expect_err(&format!("expected rejection for {bad:?}"));
        assert!(!err.to_string().is_empty());
    }

    let dir_err = validate_avds_path(dir.path()).expect_err("existing directory must be rejected");
    assert!(dir_err.to_string().contains("directory"), "got {dir_err}");

    let (target, parent) = validate_avds_path(Path::new("out.avds")).expect("bare filename valid");
    assert_eq!(target, PathBuf::from("out.avds"));
    assert_eq!(parent, PathBuf::from("."));
}

#[test]
fn collector_new_rejects_zero_frames_missing_parent_and_readonly_parent() {
    let dir = TempDir::new().expect("tempdir");
    let meta = sample_meta(PlanesMeasured::Luma);

    let zero_err = AvdsCollector::new(&dir.path().join("zero.avds"), &meta, 0)
        .err()
        .expect("zero frames must fail");
    assert!(
        zero_err.to_string().contains("at least one frame"),
        "got {zero_err}"
    );

    let missing_path = dir.path().join("no_such_dir").join("out.avds");
    assert!(
        AvdsCollector::new(&missing_path, &meta, 4).is_err(),
        "missing parent dir must fail"
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let readonly_dir = dir.path().join("readonly");
        fs::create_dir(&readonly_dir).expect("create readonly dir");
        fs::set_permissions(&readonly_dir, fs::Permissions::from_mode(0o555)).expect("chmod 555");

        let probe_is_root = fs::File::create(readonly_dir.join(".root-probe")).is_ok();
        if !probe_is_root {
            let result = AvdsCollector::new(&readonly_dir.join("out.avds"), &meta, 4);
            assert!(result.is_err(), "readonly parent dir must fail");
        }

        fs::set_permissions(&readonly_dir, fs::Permissions::from_mode(0o755)).expect("restore perms");
    }
}

#[test]
fn collector_linear_record_and_serve_persists_valid_avds_without_stray_temps() {
    let dir = TempDir::new().expect("tempdir");
    let target = dir.path().join("linear.avds");
    let meta = sample_meta(PlanesMeasured::LumaChroma);

    let mut collector = AvdsCollector::new(&target, &meta, 6).expect("collector creation");
    collector
        .record_chunks(0, 0, synthetic_chunks(0, 3, 1.0, true))
        .expect("first batch");
    collector
        .record_chunks(0, 0, synthetic_chunks(3, 3, 4.0, true))
        .expect("second batch");

    assert!(collector.all_measured());
    assert!(!collector.all_served());
    assert!(!collector.is_ready_to_finalize());
    assert!(!target.exists(), "must not persist before all frames are served");

    for frame in 0..6 {
        collector.mark_served(frame);
    }

    assert!(collector.is_ready_to_finalize());
    collector.finalize().expect("finalize");
    assert!(!collector.is_active());
    assert!(target.exists());
    assert_eq!(temp_entries(dir.path()), vec![target.clone()]);

    let file = fs::File::open(&target).expect("open avds");
    let (read_meta, rows) = read_avds(file).expect("read_avds");
    assert_eq!(read_meta.frames, 6);
    assert_eq!(read_meta.planes_measured, PlanesMeasured::LumaChroma);
    assert_eq!(rows.len(), 6);
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row.frame, index as u64);
        assert_eq!(row.scene, 0);
        assert_eq!(row.first_of_scene, index == 0);
        assert!(row.table.is_some());
        assert!(row.chroma_table.is_some());
    }
}

#[test]
fn collector_handles_out_of_order_warmup_trimming_and_duplicates() {
    let dir = TempDir::new().expect("tempdir");
    let target = dir.path().join("ooo.avds");
    let meta = sample_meta(PlanesMeasured::Luma);

    let mut collector = AvdsCollector::new(&target, &meta, 5).expect("collector creation");

    // Out-of-order frames 2..5 with warmup frame 1 trimmed (`stream_valid_from = 2`).
    collector
        .record_chunks(1, 2, synthetic_chunks(0, 4, 10.0, false))
        .expect("mid-clip chunk");
    // Overwrite held frame 3 before frame 0 arrives.
    collector
        .record_chunks(3, 3, synthetic_chunks(0, 1, 99.0, false))
        .expect("overwrite held frame 3");
    // Now deliver frames 0..2, which flushes 0..5.
    collector
        .record_chunks(0, 0, synthetic_chunks(0, 2, 1.0, false))
        .expect("prefix chunk");
    // Duplicate after already written to AvdsWriter is ignored.
    collector
        .record_chunks(0, 0, synthetic_chunks(0, 3, 50.0, false))
        .expect("duplicate after write");

    for frame in 0..5 {
        collector.mark_served(frame);
    }

    collector.finalize().expect("finalize");

    let file = fs::File::open(&target).expect("open avds");
    let (_, rows) = read_avds(file).expect("read_avds");
    assert_eq!(rows.len(), 5);
    assert_eq!(rows[0].frame_sigma.as_ref().unwrap()[0], 1.0);
    assert_eq!(rows[1].frame_sigma.as_ref().unwrap()[0], 2.0);
    assert_eq!(rows[2].frame_sigma.as_ref().unwrap()[0], 11.0);
    assert_eq!(
        rows[3].frame_sigma.as_ref().unwrap()[0],
        99.0,
        "later held row must overwrite earlier speculative row"
    );
    assert_eq!(rows[4].frame_sigma.as_ref().unwrap()[0], 13.0);
}

#[test]
fn collector_early_drop_cleans_up_temp_and_preserves_existing_file() {
    let dir = TempDir::new().expect("tempdir");
    let target = dir.path().join("existing.avds");
    fs::write(&target, b"original-content").expect("seed existing file");
    let meta = sample_meta(PlanesMeasured::Luma);

    {
        let mut collector = AvdsCollector::new(&target, &meta, 4).expect("collector creation");
        collector
            .record_chunks(0, 0, synthetic_chunks(0, 4, 1.0, false))
            .expect("record all");
        collector.mark_served(0);
        // Drop without serving frames 1..4.
    }

    assert_eq!(fs::read(&target).expect("read existing"), b"original-content");
    assert_eq!(temp_entries(dir.path()), vec![target]);
}

#[test]
fn collector_atomic_overwrite_replaces_existing_file() {
    let dir = TempDir::new().expect("tempdir");
    let target = dir.path().join("overwrite.avds");
    fs::write(&target, b"stale-bytes").expect("seed existing file");
    let meta = sample_meta(PlanesMeasured::Luma);

    let mut collector = AvdsCollector::new(&target, &meta, 2).expect("collector creation");
    collector
        .record_chunks(0, 0, synthetic_chunks(0, 2, 1.0, false))
        .expect("record");
    collector.mark_served(0);
    collector.mark_served(1);
    collector.finalize().expect("finalize");

    let file = fs::File::open(&target).expect("open overwritten avds");
    let (read_meta, rows) = read_avds(file).expect("read_avds");
    assert_eq!(read_meta.frames, 2);
    assert_eq!(rows.len(), 2);
}

#[test]
fn collector_validation_failure_aborts_and_unlinks_temp_immediately() {
    let dir = TempDir::new().expect("tempdir");
    let target = dir.path().join("mismatch.avds");
    let meta = sample_meta(PlanesMeasured::LumaChroma);

    // Chroma missing when LumaChroma expected.
    let mut collector = AvdsCollector::new(&target, &meta, 4).expect("collector creation");
    assert!(
        collector
            .record_chunks(0, 0, synthetic_chunks(0, 2, 1.0, false))
            .is_err(),
        "missing chroma must fail"
    );
    assert!(
        !collector.is_active(),
        "error must transition collector to Aborted"
    );
    assert!(
        temp_entries(dir.path()).is_empty(),
        "aborted collector must unlink temp file immediately"
    );

    // Non-contiguous luma chunks.
    let luma_meta = sample_meta(PlanesMeasured::Luma);
    let mut collector = AvdsCollector::new(&target, &luma_meta, 6).expect("collector creation");
    let gapped = IndexedGrainChunks {
        luma: vec![synthetic_luma_chunk(0, 2, 1.0), synthetic_luma_chunk(3, 2, 2.0)],
        chroma: Vec::new(),
    };
    assert!(
        collector.record_chunks(0, 0, gapped).is_err(),
        "non-contiguous chunks must fail"
    );
    assert!(!collector.is_active());
    assert!(temp_entries(dir.path()).is_empty());
}
