use super::cases::{PersistCase, PersistOutput, ProjectCase};
use super::persistence_checks::{
    check_projections_and_flags_match_the_mirror,
    check_sums_match_the_mirror_at_every_lag,
    check_the_luma_gate_reads_the_denoised_output,
};
use crate::gpu::{GpuBuffer, GpuClient};
use crate::grain::GrainGeometry;
use crate::grain::consts::{CELL, PERSISTENCE_LAGS, pattern_words, persistence_partials_len};
use crate::grain::persistence::{
    PersistPlan,
    ProjectFrame,
    persist_blocks,
    run_grain_persist,
    run_grain_persist_reduce,
    run_grain_project,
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
    let plan = PersistPlan {
        channel: case.channel,
        lags: PERSISTENCE_LAGS as u32,
        luma_band: case.luma_band,
        record_offset: 0,
        sigma_hint: 0.0,
    };
    let words = pattern_words();
    let patterns = upload_read_only(&client, &words);
    let zeros = vec![0.0f32; plane.history_len()];
    let history = upload(&client, &zeros);

    for frame in &case.frames {
        let input = upload_read_only(&client, &frame.source);
        let output = upload_read_only(&client, &frame.denoised);
        let project_frame = ProjectFrame {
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

#[test]
fn grain_project_accepts_wide_ramp_and_static_frozen_with_sigma_hint_and_rejects_edges() {
    use super::synthetic::gaussian_field;
    use crate::grain::consts::{HISTORY_ENTRY_LEN, PROJECTIONS};

    let client = test_gpu_client();
    let width = 128_u32;
    let height = 128_u32;
    let pixels = (width * height) as usize;
    let cells = ((width / CELL) * (height / CELL)) as usize;
    let sigma = 12.0 / 255.0_f32;
    let grain = gaussian_field(width as usize, height as usize, 740);
    let geometry = GrainGeometry {
        width,
        height,
        channels: 1,
        blocks_x: 1,
        blocks_y: 1,
        step: CELL,
        ring_frames: 1,
    };
    let words = pattern_words();
    let patterns = upload_read_only(&client, &words);
    let history_len = cells * 9 * HISTORY_ENTRY_LEN;

    let count_flagged = |source: &[f32], denoised: &[f32], sigma_hint: f32| -> usize {
        let input = upload_read_only(&client, source);
        let output = upload_read_only(&client, denoised);
        let history = upload(&client, &vec![0.0_f32; history_len]);
        let frame = ProjectFrame {
            input: &input,
            output: &output,
            frame_slot: 0,
        };
        let plan = PersistPlan {
            channel: 0,
            lags: PERSISTENCE_LAGS as u32,
            luma_band: true,
            record_offset: 0,
            sigma_hint,
        };
        run_grain_project(&client, &geometry, &frame, &plan, &patterns, &history, 0).expect("project queues");
        let host: Vec<f32> = client.read(&history).expect("read history");
        let slot0 = &host[..cells * HISTORY_ENTRY_LEN];
        slot0
            .as_chunks::<HISTORY_ENTRY_LEN>()
            .0
            .iter()
            .filter(|entry| entry[PROJECTIONS] > 0.5)
            .count()
    };

    // 1. WideRamp (0.50 codes/px) with clean denoised ramp passes every cell.
    let mut ramp_out = vec![0.0_f32; pixels];
    let mut ramp_in = vec![0.0_f32; pixels];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            let base = 0.25 + (0.50 / 255.0) * x as f32;
            ramp_out[idx] = base;
            ramp_in[idx] = (base + sigma * grain[idx] as f32).clamp(0.05, 0.95);
        }
    }
    assert_eq!(count_flagged(&ramp_in, &ramp_out, 0.0), cells);

    // 2. StaticFrozen (out_t == input): without sigma_hint all cells fail; with sigma_hint = sigma
    //    the grain-like triangle accepts > 50% of cells (exact range(64 N(0,1)) < 5.0 rate is ~64%).
    assert_eq!(
        count_flagged(&ramp_in, &ramp_in, 0.0),
        0,
        "StaticFrozen without sigma_hint must reject all cells"
    );
    let frozen_flagged = count_flagged(&ramp_in, &ramp_in, sigma);
    assert!(
        frozen_flagged * 2 > cells,
        "StaticFrozen with sigma_hint should flag > 50% of cells, got {frozen_flagged}/{cells}"
    );

    // 3. 10/255 edge step in every cell fails even with sigma_hint = 0.0.
    let mut edge_out = vec![0.0_f32; pixels];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            edge_out[idx] = if (x % 8) < 4 { 0.5 } else { 0.5 + 10.0 / 255.0 };
        }
    }
    assert_eq!(count_flagged(&ramp_in, &edge_out, 0.0), 0);

    // 4. Weak static texture (amplitude 0.8 * sigma) with denoised texture preserved in out_t fails.
    let mut tex_out = vec![0.0_f32; pixels];
    let mut tex_in = vec![0.0_f32; pixels];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            let sign = if ((x / 2) + (y / 2)).is_multiple_of(2) {
                1.0_f32
            } else {
                -1.0_f32
            };
            let base = 0.5 + sign * 0.8 * sigma;
            tex_out[idx] = base;
            tex_in[idx] = (base + sigma * grain[idx] as f32).clamp(0.05, 0.95);
        }
    }
    let tex_flagged = count_flagged(&tex_in, &tex_out, sigma);
    assert!(
        tex_flagged * 20 < cells,
        "weak static texture should flag < 5% of cells, got {tex_flagged}/{cells}"
    );
}
