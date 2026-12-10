use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::nl4d_gpu::{
    GrainBenchFields,
    GrainBenchFrame,
    GrainBenchPlane,
    GrainBenchSaved,
    GrainMeasureBuffers,
    measure,
    persist_blocks,
    project,
    run_grain_persist,
    run_grain_persist_reduce,
    run_grain_reduce_partials,
    save_vectors,
};
use cubecl::prelude::*;

use super::compare_or_report;
use crate::kernels::grain::{
    FRAME_RECORD_LEN,
    GRAIN_SIZES,
    GrainMeasureBench,
    GrainPersistBench,
    GrainPersistReduceBench,
    GrainProjectBench,
    GrainReducePartialsBench,
    GrainSaveVectorsBench,
    GrainSize,
    HIST_TOTAL,
    HISTORY_ENTRY_LEN,
    HISTORY_FRAMES,
    MEASURED_FRAME,
    NEIGHBOURS,
    PARTIAL_LANES,
    PERSISTENCE_LAGS,
    RING,
    SAVED_ENTRY,
    SAVED_NEIGHBOUR,
    STEP,
};

/// The ring slots a measure row reads, the frame and its moved copy.
const MEASURE_RING: u32 = 2;

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    for &size in GRAIN_SIZES {
        let save_bench = GrainSaveVectorsBench {
            client: cubecl.clone(),
            size,
        };
        let launch = save_launch(gpu, &save_bench);
        compare_or_report(cubecl, &save_bench, gpu, launch);

        for chroma in [false, true] {
            let measure_bench = GrainMeasureBench {
                client: cubecl.clone(),
                size,
                chroma,
            };
            let launch = measure_launch(gpu, &measure_bench);
            compare_or_report(cubecl, &measure_bench, gpu, launch);
        }

        let reduce_bench = GrainReducePartialsBench {
            client: cubecl.clone(),
            size,
        };
        let launch = reduce_launch(gpu, &reduce_bench);
        compare_or_report(cubecl, &reduce_bench, gpu, launch);

        for chroma in [false, true] {
            let project_bench = GrainProjectBench {
                client: cubecl.clone(),
                size,
                chroma,
            };
            let launch = project_launch(gpu, &project_bench);
            compare_or_report(cubecl, &project_bench, gpu, launch);
        }

        let persist_bench = GrainPersistBench {
            client: cubecl.clone(),
            size,
        };
        let launch = persist_launch(gpu, &persist_bench);
        compare_or_report(cubecl, &persist_bench, gpu, launch);

        let persist_reduce_bench = GrainPersistReduceBench {
            client: cubecl.clone(),
            size,
        };
        let launch = persist_reduce_launch(gpu, &persist_reduce_bench);
        compare_or_report(cubecl, &persist_reduce_bench, gpu, launch);
    }
}

/// The plane of `size` with `channels` samples per pixel over `ring_frames` frames.
fn bench_plane(size: GrainSize, channels: u32, ring_frames: u32) -> GrainBenchPlane {
    GrainBenchPlane {
        width: size.width,
        height: size.height,
        channels,
        step: STEP,
        ring_frames,
    }
}

/// Bytes in `size`'s history, an entry per cell for each history frame.
fn history_bytes(size: GrainSize) -> u64 {
    let entries = u64::from(HISTORY_FRAMES) * size.cells() as u64;

    entries * HISTORY_ENTRY_LEN as u64 * WORD_BYTES
}

/// The rust-gpu copy of the CubeCL row's neighbour into its ring entry.
fn save_launch(
    gpu: &GpuClient,
    bench: &GrainSaveVectorsBench,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let plane = bench_plane(bench.size, 1, RING);
    let blocks = u64::from(bench.size.blocks());
    let host = bench.host_fields();
    let mv_field = gpu.upload_read_only(&host.mv)?;
    let confidence = gpu.upload_read_only(&host.conf)?;
    let saved_mv = gpu.alloc(u64::from(RING) * blocks * 2 * WORD_BYTES)?;
    let saved_conf = gpu.alloc(u64::from(RING) * blocks * WORD_BYTES)?;

    let launch = move |gpu: &GpuClient| {
        let fields = GrainBenchFields {
            mv_field: &mv_field,
            confidence: &confidence,
            neighbours: NEIGHBOURS,
        };
        let saved = GrainBenchSaved {
            saved_mv: &saved_mv,
            saved_conf: &saved_conf,
        };

        save_vectors(gpu, &plane, &fields, &saved, SAVED_NEIGHBOUR, SAVED_ENTRY)
    };

    Ok(launch)
}

/// The rust-gpu measure of the CubeCL row's frame into the last chunk slot.
fn measure_launch(
    gpu: &GpuClient,
    bench: &GrainMeasureBench,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let size = bench.plane();
    let plane = bench_plane(size, bench.channels(), MEASURE_RING);
    let chroma = bench.chroma;
    let means_blocks_x = bench.means_blocks_x();
    let host = bench.host();

    // The CubeCL row reads one saved entry. The wrapper binds one per ring slot.
    let mut saved_mv_host = host.saved_mv.clone();
    saved_mv_host.extend_from_slice(&host.saved_mv);
    let mut saved_conf_host = host.saved_conf.clone();
    saved_conf_host.extend_from_slice(&host.saved_conf);

    let input = gpu.upload_read_only(&host.ring)?;
    let output = gpu.upload_read_only(&host.out_t)?;
    let saved_mv = gpu.upload_read_only(&saved_mv_host)?;
    let saved_conf = gpu.upload_read_only(&saved_conf_host)?;
    let edges = gpu.upload_read_only(&host.edges)?;
    let luma_means = gpu.upload_read_only(&host.means)?;
    let hist = gpu.upload(&host.hist)?;
    let partials_words = (size.cells() * PARTIAL_LANES) as u64;
    let partials = gpu.alloc(partials_words.max(1) * WORD_BYTES)?;
    let chunk = gpu.alloc(WORD_BYTES)?;
    let hist_offset = (MEASURED_FRAME * HIST_TOTAL) as u32;

    let launch = move |gpu: &GpuClient| {
        let held_means = chroma.then_some(&luma_means);
        let buffers = GrainMeasureBuffers {
            input: &input,
            output: &output,
            saved: GrainBenchSaved {
                saved_mv: &saved_mv,
                saved_conf: &saved_conf,
            },
            edges: &edges,
            luma_means: held_means,
            hist: &hist,
            partials: &partials,
            chunk: &chunk,
        };

        measure(gpu, &plane, chroma, means_blocks_x, &buffers, hist_offset)
    };

    Ok(launch)
}

/// The rust-gpu add of the CubeCL row's partials into the last chunk slot.
fn reduce_launch(
    gpu: &GpuClient,
    bench: &GrainReducePartialsBench,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let host = bench.host();
    let partials = gpu.upload_read_only(&host.partials)?;
    let chunk = gpu.upload(&host.chunk)?;
    let record_offset = bench.record_offset();
    let cells = bench.size.cells() as u32;

    let launch = move |gpu: &GpuClient| {
        let partials_range = partials.whole();
        let chunk_range = chunk.whole();

        run_grain_reduce_partials(gpu, partials_range, chunk_range, record_offset, cells)
    };

    Ok(launch)
}

/// The rust-gpu projection of the CubeCL row's frame into history slot 1.
fn project_launch(
    gpu: &GpuClient,
    bench: &GrainProjectBench,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let size = bench.plane();
    let plane = bench_plane(size, bench.channels(), 1);
    let chroma = bench.chroma;
    let host = bench.host();
    let input = gpu.upload_read_only(&host.input)?;
    let output = gpu.upload_read_only(&host.output)?;
    let patterns = gpu.upload_read_only(&host.patterns)?;
    let history = gpu.alloc(history_bytes(size))?;

    let launch = move |gpu: &GpuClient| {
        let frame = GrainBenchFrame {
            input: &input,
            output: &output,
        };

        project(gpu, &plane, chroma, &frame, &patterns, &history, 1)
    };

    Ok(launch)
}

/// The rust-gpu persist of every lag from the CubeCL row's full history, then the final reduce.
fn persist_launch(
    gpu: &GpuClient,
    bench: &GrainPersistBench,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let size = bench.size;
    let history_host = bench.host_history();
    let record_host = vec![0.0f32; FRAME_RECORD_LEN];
    let history = gpu.upload_read_only(&history_host)?;
    let record = gpu.upload(&record_host)?;
    let partials_len = size.persist_partials_len() as u64;
    let partials = gpu.alloc(partials_len * WORD_BYTES)?;
    let cells = size.cells() as u32;
    let blocks = persist_blocks(size.width, size.height);
    let now_slot = HISTORY_FRAMES - 1;

    let launch = move |gpu: &GpuClient| {
        let history_range = history.whole();
        let partials_range = partials.whole();
        let record_range = record.whole();
        run_grain_persist(
            gpu,
            history_range,
            partials_range,
            now_slot,
            cells,
            PERSISTENCE_LAGS,
        )?;

        run_grain_persist_reduce(gpu, partials_range, record_range, 0, blocks, PERSISTENCE_LAGS)
    };

    Ok(launch)
}

/// The rust-gpu add of the CubeCL row's block partials into one frame record.
fn persist_reduce_launch(
    gpu: &GpuClient,
    bench: &GrainPersistReduceBench,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let size = bench.size;
    let partials_host = bench.host_partials();
    let record_host = vec![0.0f32; FRAME_RECORD_LEN];
    let partials = gpu.upload_read_only(&partials_host)?;
    let record = gpu.upload(&record_host)?;
    let blocks = persist_blocks(size.width, size.height);

    let launch = move |gpu: &GpuClient| {
        let partials_range = partials.whole();
        let record_range = record.whole();

        run_grain_persist_reduce(gpu, partials_range, record_range, 0, blocks, PERSISTENCE_LAGS)
    };

    Ok(launch)
}
