// The test, its helper and their imports are gated because the `Vulkan` accelerator variant only
// exists with the `vulkan` feature, and gating the imports keeps cpu-only builds free of warnings.
#[cfg(feature = "vulkan")]
use std::collections::VecDeque;

#[cfg(feature = "vulkan")]
use av_denoise::{PlanarDenoiser, Planes};

#[cfg(feature = "vulkan")]
use super::{temporal_opts, tiny_layout, tiny_planes};
#[cfg(feature = "vulkan")]
use crate::pipeline::coordinator::OutputMsg;
use crate::pipeline::worker::{WorkerPlacement, WorkerSettings};
#[cfg(feature = "vulkan")]
use crate::pipeline::worker::{flush_worker, push_with_drain};

#[cfg(feature = "vulkan")]
#[test]
fn flush_worker_errors_when_coordinator_has_disconnected() {
    let layout = tiny_layout();
    let options = temporal_opts();
    let mut denoiser = PlanarDenoiser::create(&options, layout).expect("denoiser construction failed");
    let planes = tiny_planes(layout);

    // One push into a temporal window leaves a trailing tail that `flush` pads and emits.
    denoiser.push(&planes).expect("push failed");

    let mut pending: VecDeque<u64> = VecDeque::new();
    pending.push_back(0);
    let mut free_planes: Vec<Planes> = Vec::new();

    let (output_tx, output_rx) = crossbeam_channel::unbounded::<OutputMsg>();
    drop(output_rx);

    let err = flush_worker(
        &mut denoiser,
        &mut pending,
        layout,
        &mut free_planes,
        None,
        &output_tx,
    )
    .expect_err("expected the coordinator disconnect to surface as an error");

    assert!(
        err.to_string().contains("disconnect"),
        "error should mention the coordinator disconnect: {err}"
    );
}

#[cfg(feature = "vulkan")]
#[test]
fn worker_pipeline_recycles_planes_across_steady_state_and_flush() {
    let layout = tiny_layout();
    let options = temporal_opts();
    let frame_count = 8_u64;

    let frames: Vec<Planes> = (0..frame_count)
        .map(|idx| {
            let mut p = tiny_planes(layout);
            p.y.fill(20_u8.wrapping_add(idx as u8 * 19));
            p.u.fill(90_u8.wrapping_add(idx as u8 * 7));
            p.v.fill(140_u8.wrapping_add(idx as u8 * 11));
            p
        })
        .collect();

    // Non-recycled reference using direct push/recv/flush.
    let mut ref_denoiser = PlanarDenoiser::create(&options, layout).expect("reference denoiser");
    let mut ref_outputs: Vec<Planes> = Vec::new();
    for frame in &frames {
        loop {
            match ref_denoiser.push(frame) {
                Ok(()) => break,
                Err(av_denoise::DenoiserError::QueueFull) => {
                    if let Some(denoised) = ref_denoiser.recv().expect("ref recv") {
                        ref_outputs.push(denoised);
                    }
                },
                Err(err) => panic!("unexpected reference push error: {err:?}"),
            }
        }
    }
    ref_denoiser
        .flush(|denoised| ref_outputs.push(denoised))
        .expect("ref flush");
    assert_eq!(ref_outputs.len(), frame_count as usize);

    // Recycled worker pipeline using push_with_drain + flush_worker.
    let mut denoiser = PlanarDenoiser::create(&options, layout).expect("worker denoiser");
    let mut pending: VecDeque<u64> = VecDeque::new();
    let mut free_planes: Vec<Planes> = vec![tiny_planes(layout)];
    let (output_tx, output_rx) = crossbeam_channel::unbounded::<OutputMsg>();

    for (idx, frame) in frames.iter().cloned().enumerate() {
        push_with_drain(
            &mut denoiser,
            &mut pending,
            idx as u64,
            frame,
            layout,
            &mut free_planes,
            None,
            &output_tx,
        )
        .expect("push_with_drain");
    }

    assert!(
        !free_planes.is_empty(),
        "free_planes should capture pushed input planes for steady-state reuse"
    );

    flush_worker(
        &mut denoiser,
        &mut pending,
        layout,
        &mut free_planes,
        None,
        &output_tx,
    )
    .expect("flush_worker");
    drop(output_tx);

    let emitted: Vec<OutputMsg> = output_rx.iter().collect();
    assert_eq!(emitted.len(), frame_count as usize);

    for (idx, (msg, expected)) in emitted.iter().zip(&ref_outputs).enumerate() {
        assert_eq!(msg.global_idx, idx as u64, "output frame index mismatch");
        assert_eq!(msg.planes.y, expected.y, "frame {idx} Y plane mismatch");
        assert_eq!(msg.planes.u, expected.u, "frame {idx} U plane mismatch");
        assert_eq!(msg.planes.v, expected.v, "frame {idx} V plane mismatch");
    }
}

#[test]
fn several_workers_default_to_shared_queues_with_own_device_fallback() {
    let several = WorkerSettings::for_run(2, false, false);
    let several_shared = WorkerSettings::for_run(2, false, true);
    let one = WorkerSettings::for_run(1, false, false);
    let timed = WorkerSettings::for_run(3, true, false);

    assert_eq!(several.placement, WorkerPlacement::SharedQueuesOrOwnDevice);
    assert_eq!(several_shared.placement, WorkerPlacement::SharedDevice);
    assert_eq!(one.placement, WorkerPlacement::SharedDevice);
    assert_eq!(timed.placement, WorkerPlacement::SharedQueuesOrOwnDevice);
    assert!(timed.device_timing);
    assert!(!several.device_timing);
}
