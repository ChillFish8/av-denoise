#[cfg(feature = "vulkan")]
use std::io::{Cursor, Read};
use std::time::Duration;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use av_denoise::accelerate::Accelerator;
use av_denoise::{PlanarTiming, PlaneTiming};

#[cfg(feature = "vulkan")]
use super::{SharedBuffer, multi_scene_clip, temporal_opts};
use crate::pipeline::report::{RunSummary, WorkerTiming, busy_share, busy_streams, format_report};
#[cfg(feature = "vulkan")]
use crate::pipeline::source::open_y4m;
#[cfg(feature = "vulkan")]
use crate::pipeline::{RunSettings, run_with};
#[cfg(feature = "vulkan")]
use crate::progress::ProgressVisibility;

fn plane(busy_ms: Option<u64>) -> PlaneTiming {
    let device_busy = busy_ms.map(Duration::from_millis);
    PlaneTiming { device_busy }
}

fn summary(luma_busy: Option<u64>) -> RunSummary {
    let planes = PlanarTiming {
        blocked: Duration::from_millis(150),
        submit: Duration::from_millis(600),
        frames: 50,
        luma: Some(plane(luma_busy)),
        chroma: Some(plane(Some(250))),
    };
    let worker = WorkerTiming {
        wall: Duration::from_secs(1),
        setup: Duration::from_millis(100),
        idle: Duration::from_millis(100),
        planes,
        accelerator: None,
    };

    RunSummary {
        wall: Duration::from_secs(2),
        frames: 50,
        workers: vec![worker],
        per_worker_queues: false,
    }
}

#[test]
fn the_report_gives_shared_host_time_and_per_plane_busy_share() {
    let measured = summary(Some(1000));
    let report = format_report(&measured);

    assert!(report.contains("50 frames in 2.00 s (25.00 fps)"), "{report}");
    assert!(report.contains("luma"), "{report}");
    assert!(report.contains("blocked 3.00 ms"), "blocked per frame: {report}");
    assert!(report.contains("submit 12.00 ms"), "submit per frame: {report}");
    assert!(report.contains("50.0%"), "luma busy share: {report}");
    assert!(report.contains("12.5%"), "chroma busy share: {report}");
}

#[test]
fn host_time_is_printed_once_for_every_plane() {
    let measured = summary(None);
    let report = format_report(&measured);
    let host_lines = report.lines().filter(|line| line.contains("blocked")).count();

    assert_eq!(host_lines, 1, "{report}");
}

#[test]
fn a_plane_without_device_time_reports_not_available() {
    let measured = summary(None);
    let report = format_report(&measured);
    let luma_line = report
        .lines()
        .find(|line| line.trim_start().starts_with("luma"))
        .expect("luma row");

    assert!(luma_line.contains("n/a"), "{report}");
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn two_workers_on(accelerator: Option<Accelerator>) -> RunSummary {
    let mut measured = summary(Some(1000));
    measured.workers[0].accelerator = accelerator;

    let second = measured.workers[0].clone();
    measured.workers.push(second);
    measured
}

#[test]
fn a_single_worker_heading_is_singular() {
    let measured = summary(None);
    let report = format_report(&measured);

    assert!(report.starts_with("Timing report, 1 worker, "), "{report}");
}

#[test]
fn busy_share_is_the_mean_over_every_stream() {
    let busy = Some(Duration::from_millis(3000));
    let wall = Duration::from_secs(2);

    let one_stream = busy_share(busy, wall, 1);
    let two_streams = busy_share(busy, wall, 2);

    assert_eq!(one_stream, "150.0%");
    assert_eq!(two_streams, "75.0%");
}

#[test]
fn workers_on_a_shared_queue_count_as_one_stream() {
    let streams = busy_streams(true, 3);

    assert_eq!(streams, 1);
}

#[test]
fn workers_on_separate_streams_count_one_stream_each() {
    let streams = busy_streams(false, 3);

    assert_eq!(streams, 3);
}

#[cfg(feature = "vulkan")]
#[test]
fn workers_on_a_shared_queue_share_one_busy_figure() {
    let measured = two_workers_on(Some(Accelerator::Vulkan));
    let report = format_report(&measured);

    assert!(report.starts_with("Timing report, 2 workers, "), "{report}");
    assert!(report.contains("100.0%"), "luma busy over one queue: {report}");
    assert!(report.contains("25.0%"), "chroma busy over one queue: {report}");
}

#[cfg(feature = "vulkan")]
#[test]
fn workers_with_per_worker_queues_report_the_mean_busy_share() {
    let mut measured = two_workers_on(Some(Accelerator::Vulkan));
    measured.per_worker_queues = true;
    let report = format_report(&measured);

    assert!(report.starts_with("Timing report, 2 workers, "), "{report}");
    assert!(report.contains("50.0%"), "luma busy per queue: {report}");
    assert!(report.contains("12.5%"), "chroma busy per queue: {report}");
    assert!(
        report.contains("each worker submits to its own queue on the shared device"),
        "{report}"
    );
}

#[cfg(feature = "metal")]
#[test]
fn workers_on_separate_streams_report_the_mean_busy_share() {
    let measured = two_workers_on(Some(Accelerator::Metal));
    let report = format_report(&measured);

    assert!(report.contains("50.0%"), "luma busy per stream: {report}");
    assert!(report.contains("12.5%"), "chroma busy per stream: {report}");
    assert!(report.contains("the mean over the workers' streams"), "{report}");
}

#[test]
fn unaccounted_time_is_what_the_parts_leave() {
    let measured = summary(None);
    let worker = &measured.workers[0];

    assert_eq!(worker.denoising(), Duration::from_millis(750));
    assert_eq!(worker.unaccounted(), Duration::from_millis(50));
}

#[cfg(feature = "vulkan")]
fn run_clip(bytes: Vec<u8>, workers: usize, timing_report: bool) -> (Vec<u8>, RunSummary) {
    let output = SharedBuffer::default();
    let writer = output.clone();
    let options = temporal_opts();
    let opener = move || {
        let cursor = Cursor::new(bytes);
        let reader: Box<dyn Read> = Box::new(cursor);
        open_y4m(reader)
    };
    let settings = RunSettings {
        workers: Some(workers),
        frame_budget_bytes: Some(1 << 30),
        progress: ProgressVisibility::default(),
        avds: None,
        timing_report,
        shared_device: false,
    };

    let summary = run_with(&options, opener, settings, writer).expect("the run succeeds");
    let written = output.0.lock().expect("buffer lock").clone();

    (written, summary)
}

#[cfg(feature = "vulkan")]
#[test]
fn every_workers_parts_add_up_to_its_wall_time() {
    let clip = multi_scene_clip(30);
    let (_, summary) = run_clip(clip, 1, true);

    assert_eq!(summary.frames, 30);

    let worker = &summary.workers[0];
    let margin = worker.wall / 10 + Duration::from_millis(50);
    assert!(worker.unaccounted() <= margin, "{worker:?}");

    let covered = worker.setup + worker.idle + worker.denoising();
    assert!(covered <= worker.wall + Duration::from_millis(5), "{worker:?}");
}

#[cfg(feature = "vulkan")]
#[test]
fn the_timing_report_leaves_the_output_unchanged() {
    let clip = multi_scene_clip(30);
    let plain_clip = clip.clone();
    let (plain, _) = run_clip(plain_clip, 2, false);
    let (reported, summary) = run_clip(clip, 2, true);

    assert_eq!(reported, plain);
    assert!(summary.per_worker_queues);
}

#[cfg(feature = "vulkan")]
#[test]
fn deterministic_and_single_worker_runs_stay_on_one_queue() {
    let clip = multi_scene_clip(10);
    let (_, single_summary) = run_clip(clip.clone(), 1, false);
    assert!(!single_summary.per_worker_queues);

    let output = SharedBuffer::default();
    let writer = output.clone();
    let options = av_denoise::PlaneOptions {
        deterministic: true,
        ..temporal_opts()
    };
    let opener = move || {
        let cursor = Cursor::new(clip);
        let reader: Box<dyn Read> = Box::new(cursor);
        open_y4m(reader)
    };
    let settings = RunSettings {
        workers: Some(2),
        frame_budget_bytes: Some(1 << 30),
        progress: ProgressVisibility::default(),
        avds: None,
        timing_report: false,
        shared_device: false,
    };

    let det_summary = run_with(&options, opener, settings, writer).expect("the run succeeds");
    assert!(!det_summary.per_worker_queues);
}
