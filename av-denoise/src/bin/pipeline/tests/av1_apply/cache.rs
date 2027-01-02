use std::fs::File;
use std::path::Path;

use av_denoise::avds::{AvdsFrame, AvdsMeta, PlanesMeasured, write_avds};
use av_denoise::{ChromaLayout, ChromaSiting};

use super::{default_apply_args, ffmpeg_flat_av1_ivf, test_globals};
use crate::cli::GrainPlane;
use crate::pipeline::av1_apply::run_av1_apply_with_cache_budget;

fn write_multi_scene_avds(path: &Path, width: u32, height: u32, scene_frames: u64, scenes: u32) {
    let total_frames = scene_frames * u64::from(scenes);
    let meta = AvdsMeta {
        writer: "av-denoise test".to_owned(),
        frame_rate: (25, 1),
        width,
        height,
        bit_depth: Some(8),
        subsampling: ChromaLayout::Yuv420,
        chroma_siting: ChromaSiting::Left,
        frames: total_frames,
        planes_measured: PlanesMeasured::Luma,
    };

    let mut rows = Vec::with_capacity(total_frames as usize);
    for scene_idx in 0..scenes {
        let sigma_val = (4.0 + f32::from(scene_idx as u8) * 2.5) / 255.0;
        let mut table = vec![0.0f32; 16 * 47];
        let group_start = 11 * 47;
        table[group_start] = sigma_val * sigma_val * 100_000.0;
        table[group_start + 46] = 100_000.0;
        let sigma = vec![sigma_val; 6];
        for offset in 0..scene_frames {
            let frame = u64::from(scene_idx) * scene_frames + offset;
            rows.push(AvdsFrame {
                table: Some(table.clone()),
                frame_sigma: Some(sigma.clone()),
                ..AvdsFrame::unmeasured(frame, u64::from(scene_idx), offset == 0)
            });
        }
    }

    let file = File::create(path).expect("avds creates");
    write_avds(file, &meta, &rows).expect("avds writes");
}

#[test]
fn multi_gop_compact_base_reslice_and_cache_budgets_match_bit_identically() {
    let dir = tempfile::tempdir().expect("tempdir");
    // 64 frames across 4 GOPs (-g 16) with 4 scenes (16 frames each, window_frames = 8) so
    // compact base slicing selects subsets of GOPs and Pass >= 2 exercises re-slicing.
    let Some(ivf) = ffmpeg_flat_av1_ivf(dir.path(), "multi_gop.ivf", 128, 96, 64) else {
        return;
    };
    let avds = dir.path().join("multi_gop.avds");
    write_multi_scene_avds(&avds, 128, 96, 16, 4);

    let globals = test_globals();
    let mut outputs = Vec::new();
    let mut tables = Vec::new();

    for (label, budget_bytes) in [
        ("zero", 0usize),
        ("tiny", 1024 * 1024),
        ("default", 1024 * 1024 * 1024),
    ] {
        let out_ivf = dir.path().join(format!("out_{label}.ivf"));
        let out_tbl = dir.path().join(format!("out_{label}.tbl"));
        let mut args = default_apply_args(ivf.clone(), avds.clone(), out_ivf.clone());
        args.export_table = Some(out_tbl.clone());
        args.passes = 3;
        args.window_frames = 8;
        args.skip_base_scan = true;
        args.fit.planes = vec![GrainPlane::Luma];
        args.fit.static_grain = true;

        run_av1_apply_with_cache_budget(&args, &globals, budget_bytes)
            .expect("av1-apply succeeds across cache budgets");

        outputs.push(std::fs::read(&out_ivf).expect("reads output IVF"));
        tables.push(std::fs::read(&out_tbl).expect("reads output grain table"));
    }

    assert_eq!(
        outputs[0], outputs[2],
        "0 MiB cache budget must produce bit-identical IVF to 1024 MiB cache budget"
    );
    assert_eq!(
        outputs[1], outputs[2],
        "1 MiB cache budget must produce bit-identical IVF to 1024 MiB cache budget"
    );
    assert_eq!(
        tables[0], tables[2],
        "0 MiB cache budget must produce bit-identical grain table to 1024 MiB cache budget"
    );
    assert_eq!(
        tables[1], tables[2],
        "1 MiB cache budget must produce bit-identical grain table to 1024 MiB cache budget"
    );
}

#[test]
fn bestsource_read_planes_into_matches_read_planes_at_and_reuses_capacity() {
    use av_denoise::Planes;
    use avtbx_bestsource::IndexCache;

    use crate::pipeline::bestsource::open_bestsource;

    let dir = tempfile::tempdir().expect("tempdir");
    let Some(ivf) = ffmpeg_flat_av1_ivf(dir.path(), "planes_into.ivf", 128, 96, 8) else {
        return;
    };

    let (mut ref_reader, info) = open_bestsource(&ivf, IndexCache::Disabled, false).expect("open ref");
    let (mut into_reader, _) = open_bestsource(&ivf, IndexCache::Disabled, false).expect("open into");
    let layout = info.layout;

    let mut dst = Planes {
        y: Vec::new(),
        u: Vec::new(),
        v: Vec::new(),
    };
    let mut caps = None;

    for frame_idx in 0..3i64 {
        let expected = ref_reader
            .read_planes_at(frame_idx, layout)
            .expect("read_planes_at");
        into_reader
            .read_planes_into(frame_idx, layout, &mut dst)
            .expect("read_planes_into");

        assert_eq!(dst.y, expected.y, "luma bytes mismatch on frame {frame_idx}");
        assert_eq!(dst.u, expected.u, "cb bytes mismatch on frame {frame_idx}");
        assert_eq!(dst.v, expected.v, "cr bytes mismatch on frame {frame_idx}");

        let current_caps = (dst.y.capacity(), dst.u.capacity(), dst.v.capacity());
        if let Some(prev_caps) = caps {
            assert_eq!(
                current_caps, prev_caps,
                "read_planes_into must reuse plane capacities after frame 0"
            );
        } else {
            assert!(current_caps.0 > 0, "frame 0 must allocate luma buffer");
            caps = Some(current_caps);
        }
    }
}
