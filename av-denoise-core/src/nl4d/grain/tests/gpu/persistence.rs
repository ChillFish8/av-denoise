use crate::gpu::{GpuBuffer, GpuClient};
use crate::nl4d::gpu::persistence::{
    GpuPersistPlan,
    GpuProjectFrame,
    persist_blocks,
    run_grain_persist,
    run_grain_persist_reduce,
    run_grain_project,
};
use crate::nl4d::grain::GrainGeometry;
use crate::nl4d::grain::consts::{CELL, PERSISTENCE_LAGS, pattern_words, persistence_partials_len};
use crate::nl4d::grain::tests::cases::{PersistCase, PersistOutput, ProjectCase};
use crate::nl4d::grain::tests::persistence::{
    check_projections_and_flags_match_the_mirror,
    check_sums_match_the_mirror_at_every_lag,
    check_the_luma_gate_reads_the_denoised_output,
};
use crate::testing::test_gpu_client;

fn upload_read_only<T: bytemuck::Pod>(client: &GpuClient, values: &[T]) -> GpuBuffer {
    client
        .upload_read_only(values)
        .expect("upload a read-only buffer")
}

fn upload<T: bytemuck::Pod>(client: &GpuClient, values: &[T]) -> GpuBuffer {
    client.upload(values).expect("upload a buffer")
}

fn project_on_rust_gpu(case: &ProjectCase) -> Vec<f32> {
    let client = test_gpu_client();
    let plane = case.plane;
    let geometry = GrainGeometry {
        width: plane.width,
        height: plane.height,
        channels: case.channels,
        blocks_x: 1,
        blocks_y: 1,
        step: CELL,
        ring_frames: 1,
    };
    let plan = GpuPersistPlan {
        channel: case.channel,
        lags: PERSISTENCE_LAGS as u32,
        luma_band: case.luma_band,
        record_offset: 0,
    };
    let words = pattern_words();
    let patterns = upload_read_only(&client, &words);
    let zeros = vec![0.0f32; plane.history_len()];
    let history = upload(&client, &zeros);

    for frame in &case.frames {
        let input = upload_read_only(&client, &frame.source);
        let output = upload_read_only(&client, &frame.denoised);
        let project_frame = GpuProjectFrame {
            input: &input,
            output: &output,
            frame_slot: 0,
        };

        let queued = run_grain_project(
            &client,
            &geometry,
            &project_frame,
            &plan,
            &patterns,
            &history,
            frame.slot,
        );
        queued.expect("the projection queues");
    }

    client.read(&history).expect("read the history")
}

fn persist_on_rust_gpu(case: &PersistCase) -> PersistOutput {
    let client = test_gpu_client();
    let plane = case.plane;
    let cells = plane.cells() as u32;
    let blocks = persist_blocks(plane.width, plane.height);
    let partials_len = persistence_partials_len(plane.width, plane.height, case.lags as usize);
    let partials_fill = vec![f32::NAN; partials_len as usize];
    let zeros = vec![0.0f32; case.record_len];
    let history = upload_read_only(&client, &case.history);
    let partials = upload(&client, &partials_fill);
    let record = upload(&client, &zeros);

    let history_range = history.whole();
    let partials_range = partials.whole();
    let record_range = record.whole();
    let persisted = run_grain_persist(
        &client,
        history_range,
        partials_range,
        case.now_slot,
        cells,
        case.lags,
    );
    persisted.expect("the persist queues");

    let reduced = run_grain_persist_reduce(
        &client,
        partials_range,
        record_range,
        case.record_offset,
        blocks,
        case.lags,
    );
    reduced.expect("the persist reduce queues");

    let partials = client.read(&partials).expect("read the partials");
    let record = client.read(&record).expect("read the record");

    PersistOutput { partials, record }
}

#[test]
fn projections_and_flags_match_the_mirror_on_rust_gpu() {
    check_projections_and_flags_match_the_mirror(project_on_rust_gpu);
}

#[test]
fn the_luma_gate_reads_the_denoised_output_on_rust_gpu() {
    check_the_luma_gate_reads_the_denoised_output(project_on_rust_gpu);
}

#[test]
fn sums_match_the_mirror_at_every_lag_on_rust_gpu() {
    check_sums_match_the_mirror_at_every_lag(project_on_rust_gpu, persist_on_rust_gpu);
}
