use std::collections::HashMap;
use std::ops::RangeInclusive;

use av_denoise::grain::{GrainChunk, TargetUnitWindow, UnitMeasurement};
use av_denoise::{
    Algorithm,
    ChannelIntent,
    DenoisingMode,
    Nl4dOptions,
    PlanarDenoiser,
    PlaneOptions,
    SharedDevice,
    TuningMode,
    push_needs_retry,
};
use av1_fgs::scan_ivf;
use avtbx_bestsource::IndexCache;

use super::{ffmpeg_flat_av1_ivf, test_globals};
use crate::pipeline::av1_apply::{BaseWindowCache, MeasureRunner, diff_frame_format};
use crate::pipeline::bestsource::open_bestsource;
use crate::progress::ApplyProgressBar;

fn assert_chunks_bit_identical(label: &str, lhs: &[GrainChunk], rhs: &[GrainChunk]) {
    assert_eq!(lhs.len(), rhs.len(), "{label}: chunk count mismatch");
    for (idx, (a, b)) in lhs.iter().zip(rhs).enumerate() {
        assert_eq!(a.frames, b.frames, "{label} chunk {idx}: frame count mismatch");
        assert_eq!(
            a.frame_tables.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.frame_tables.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label} chunk {idx}: frame_tables mismatch"
        );
        assert_eq!(
            a.frame_spatial_tables
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            b.frame_spatial_tables
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "{label} chunk {idx}: frame_spatial_tables mismatch"
        );
        assert_eq!(
            a.frame_removed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.frame_removed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label} chunk {idx}: frame_removed mismatch"
        );
        assert_eq!(
            a.frame_sigma.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.frame_sigma.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label} chunk {idx}: frame_sigma mismatch"
        );
        assert_eq!(
            a.frame_calm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.frame_calm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label} chunk {idx}: frame_calm mismatch"
        );
    }
}

fn plane_opts_for(measure_chroma: bool, grain_persistence: bool) -> PlaneOptions {
    let globals = test_globals();
    let nl4d_options = Nl4dOptions {
        grain_data: true,
        grain_persistence,
        ..Nl4dOptions::default()
    };
    let intent = if measure_chroma {
        ChannelIntent::LumaChroma
    } else {
        ChannelIntent::Luma
    };

    PlaneOptions {
        accelerators: globals.accelerators,
        device: globals.device,
        intent,
        mode: DenoisingMode::Temporal {
            radius: nl4d_options.temporal_radius,
        },
        algorithm: Algorithm::Nl4d(nl4d_options),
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
        deterministic: true,
    }
}

fn run_legacy_pass0(
    opts: &PlaneOptions,
    ivf_path: &std::path::Path,
    ordered: &[(TargetUnitWindow, RangeInclusive<u64>)],
) -> HashMap<usize, UnitMeasurement> {
    let (mut reader, info) = open_bestsource(ivf_path, IndexCache::Disabled, false).expect("open base IVF");
    let shared = SharedDevice::new(1);
    let mut denoiser =
        PlanarDenoiser::create_on_lane(opts, info.layout, &shared, 0).expect("legacy denoiser");
    let mut out = HashMap::with_capacity(ordered.len());

    for (window, range) in ordered {
        for frame_idx in *range.start()..=*range.end() {
            let planes = reader
                .read_planes_at(frame_idx as i64, info.layout)
                .expect("read frame");
            let push_result = denoiser.push(&planes);
            if push_needs_retry(push_result).expect("retry check") {
                let _ = denoiser.recv().expect("recv");
                denoiser.push(&planes).expect("retry push");
            }
        }

        denoiser.flush(|_| {}).expect("legacy flush");
        let drained = denoiser.drain_grain_chunks().expect("legacy drain");
        out.insert(
            window.unit_id,
            UnitMeasurement {
                unit_id: window.unit_id,
                luma_chunks: drained.luma,
                chroma_chunks: drained.chroma,
                luma_histogram: [0u64; 256],
            },
        );
    }

    out
}

#[test]
fn pass0_discard_batched_drain_matches_legacy_push_flush_bit_identically() {
    let dir = tempfile::tempdir().expect("tempdir");
    // 44 frames: one 16-frame (1-chunk) window + one 28-frame (2-chunk) window across CHUNK_FRAMES=24.
    let Some(ivf_path) = ffmpeg_flat_av1_ivf(dir.path(), "base.ivf", 128, 128, 44) else {
        eprintln!("skipping pass0 test: ffmpeg with libsvtav1/libaom-av1 unavailable");
        return;
    };

    let index = scan_ivf(&ivf_path).expect("scan base IVF");
    let ordered = vec![
        (
            TargetUnitWindow {
                unit_id: 0,
                first_frame: 0,
                last_frame: 15,
                window_first: 0,
                window_last: 15,
            },
            0..=15,
        ),
        (
            TargetUnitWindow {
                unit_id: 1,
                first_frame: 16,
                last_frame: 43,
                window_first: 16,
                window_last: 43,
            },
            16..=43,
        ),
    ];

    for measure_chroma in [false, true] {
        let legacy_opts = plane_opts_for(measure_chroma, true);
        let legacy = run_legacy_pass0(&legacy_opts, &ivf_path, &ordered);

        let fast_opts = plane_opts_for(measure_chroma, false);
        for workers in [1usize, 2usize] {
            let (mut reader, info) =
                open_bestsource(&ivf_path, IndexCache::Disabled, false).expect("open base IVF");
            let diff_format = diff_frame_format(info.layout, index.sequence().color_range, measure_chroma)
                .expect("diff format");
            let mut cache = BaseWindowCache::new(64 * 1024 * 1024);
            let progress = ApplyProgressBar::new(false);

            let mut runner =
                MeasureRunner::new(&fast_opts, info.layout, workers, false).expect("create MeasureRunner");
            let measurements = runner
                .measure_base_pass(
                    &mut reader,
                    info.layout,
                    &ordered,
                    diff_format,
                    &mut cache,
                    &progress,
                )
                .expect("measure_base_pass succeeds");
            runner.shutdown().expect("shutdown succeeds");

            assert_eq!(measurements.len(), ordered.len());
            for meas in measurements {
                let expected = &legacy[&meas.unit_id];
                let label = format!("chroma={measure_chroma} workers={workers} unit={}", meas.unit_id);
                assert_chunks_bit_identical(
                    &format!("{label} luma"),
                    &meas.luma_chunks,
                    &expected.luma_chunks,
                );
                if measure_chroma {
                    assert_chunks_bit_identical(
                        &format!("{label} chroma"),
                        &meas.chroma_chunks,
                        &expected.chroma_chunks,
                    );
                } else {
                    assert!(
                        meas.chroma_chunks.is_empty(),
                        "{label}: luma-only pass must emit empty chroma_chunks"
                    );
                }
            }
        }
    }
}
