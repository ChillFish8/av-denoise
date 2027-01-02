mod av1_apply;
mod avds_file;
mod bestsource;
mod convert;
mod coordinator;
mod decode;
mod grain_sink;
pub mod report;
mod scenes;
mod source;
mod stage;
mod staged_file;
mod tune;
mod worker;

#[cfg(test)]
mod tests;

use std::io::{IsTerminal, stdout};
use std::path::PathBuf;
use std::time::Instant;

use av_denoise::avds::{AvdsMeta, PlanesMeasured};
use av_denoise::{ChannelIntent, Depth, FrameLayout, PlaneOptions, selected_device_memory_bytes};
use avtbx_bestsource::IndexCache;

pub use self::av1_apply::run_av1_apply;
use self::avds_file::AvdsPath;
use self::convert::SourcePixel;
use self::coordinator::spawn_coordinator;
use self::decode::{DecodeThread, FrameMsg};
use self::grain_sink::GrainSink;
use self::report::{RunSummary, WorkerTiming};
use self::scenes::{Decided, SceneSplitter};
use self::source::{OpenedSource, SourceInfo};
use self::stage::{SceneJob, Stager, checked_frame_permits, frame_permit_channel};
pub use self::staged_file::StagedFile;
pub use self::tune::tune_input;
use self::worker::{WorkerJoin, WorkerSettings, spawn_workers};
use crate::cli::{InputSource, RunOptions};
use crate::progress::ProgressVisibility;
use crate::y4m_format::FLOAT_UNSUPPORTED;

const FOUR_GIB: u64 = 4 << 30;
const EIGHT_GIB: u64 = 8 << 30;

/// Scene workers used when `--workers` is not given and no memory or resolution cap applies.
pub(crate) const DEFAULT_WORKERS: usize = 2;

/// Frame budget in bytes used when `--frame-budget` is not given on GPUs above 8 GiB, 1.625 GiB.
pub(crate) const DEFAULT_FRAME_BUDGET_BYTES: u64 = 1664 << 20;

/// Frame budget in bytes used when `--frame-budget` is not given on GPUs at or below 8 GiB, 1 GiB.
const LOW_MEMORY_FRAME_BUDGET_BYTES: u64 = 1024 << 20;

/// Whether `layout` is 4K or larger by width, height, or pixel count.
fn is_4k(layout: FrameLayout) -> bool {
    let pixels = u64::from(layout.width) * u64::from(layout.height);
    layout.width >= 3840 || layout.height >= 2160 || pixels >= 3840 * 2160
}

/// Picks the worker count from an explicit override, resolution, and GPU working memory.
fn resolve_workers(layout: FrameLayout, device_memory_bytes: Option<u64>, explicit: Option<usize>) -> usize {
    if let Some(workers) = explicit {
        return workers;
    }

    if is_4k(layout) {
        return 1;
    }

    if device_memory_bytes.is_some_and(|bytes| bytes > 0 && bytes <= FOUR_GIB) {
        return 1;
    }

    DEFAULT_WORKERS
}

/// Picks the frame buffer budget from an explicit override and GPU working memory.
fn resolve_frame_budget(device_memory_bytes: Option<u64>, explicit: Option<u64>) -> u64 {
    if let Some(budget) = explicit {
        return budget;
    }

    if device_memory_bytes.is_some_and(|bytes| bytes > 0 && bytes <= EIGHT_GIB) {
        return LOW_MEMORY_FRAME_BUDGET_BYTES;
    }

    DEFAULT_FRAME_BUDGET_BYTES
}

/// How a pipeline run uses the machine and what it writes beside the video.
pub struct RunSettings {
    pub workers: Option<usize>,
    pub frame_budget_bytes: Option<u64>,
    /// Which progress indicators are visible for this run.
    pub progress: ProgressVisibility,
    /// Where to write the grain data file, when one was asked for.
    pub avds: Option<PathBuf>,
    /// Whether the workers sample device time for the timing report.
    pub timing_report: bool,
    /// Whether every worker shares one GPU device instead of opening its own.
    pub shared_device: bool,
}

/// Denoises `input` scene by scene, writing y4m on stdout.
pub fn run(
    opts: &RunOptions,
    input: &InputSource,
    cache: IndexCache,
    workers: Option<usize>,
    frame_budget_bytes: Option<u64>,
) -> Result<(), anyhow::Error> {
    let is_terminal = std::io::stderr().is_terminal();
    let progress = ProgressVisibility::resolve(opts.progress, is_terminal);
    let owned_input = input.clone();
    let indexing_visible = progress.indexing;
    let opener = move || source::open_source(&owned_input, cache, indexing_visible);
    let output = stdout();
    let avds = opts.avds.clone();
    let settings = RunSettings {
        workers,
        frame_budget_bytes,
        progress,
        avds,
        timing_report: opts.timing_report,
        shared_device: opts.shared_device,
    };

    let summary = run_with(&opts.planes, opener, settings, output)?;
    let seconds = summary.wall.as_secs_f64();
    let fps = summary.frames as f64 / seconds.max(f64::EPSILON);
    tracing::info!(
        frames = summary.frames,
        seconds = format_args!("{seconds:.2}"),
        fps = format_args!("{fps:.2}"),
        "finished denoising"
    );

    if opts.timing_report {
        let report = report::format_report(&summary);
        eprint!("{report}");
    }

    Ok(())
}

/// Denoises the source `opener` returns scene by scene, writing y4m into `output`.
///
/// Blocks until every thread in the pipeline has finished. The grain data file is written scene by
/// scene as workers finish them, and lands at its path only when every stage succeeds. When the
/// options ask for `auto` tuning and nothing is stored for this configuration, the first frames
/// are tuned on before the workers start, then denoised as usual. Returns where the run's time
/// went.
pub fn run_with<W, F>(
    planes: &PlaneOptions,
    opener: F,
    settings: RunSettings,
    output: W,
) -> Result<RunSummary, anyhow::Error>
where
    W: std::io::Write + Send + 'static,
    F: FnOnce() -> Result<OpenedSource, anyhow::Error> + Send + 'static,
{
    let RunSettings {
        workers,
        frame_budget_bytes,
        progress,
        avds,
        timing_report,
        shared_device,
    } = settings;

    let started = Instant::now();

    if workers == Some(0) {
        anyhow::bail!("--workers must be at least 1");
    }

    let avds = avds.as_deref().map(AvdsPath::create).transpose()?;

    let (decode_thread, info) = DecodeThread::spawn(opener)?;
    let layout = info.layout;

    let device_memory_bytes = if workers.is_none() || frame_budget_bytes.is_none() {
        selected_device_memory_bytes(&planes.accelerators, &planes.device)
    } else {
        None
    };
    let workers = resolve_workers(layout, device_memory_bytes, workers);
    let frame_budget_bytes = resolve_frame_budget(device_memory_bytes, frame_budget_bytes);

    tracing::info!(
        width = layout.width,
        height = layout.height,
        subsampling = ?layout.subsampling,
        depth = ?layout.depth,
        full_range = layout.full_range,
        estimated_frames = ?info.estimated_frames,
        workers,
        "input opened",
    );

    let held_frames = planes.max_held_frames(layout);
    let frame_bytes = layout.luma_bytes() + 2 * layout.chroma_bytes();
    let permits = checked_frame_permits(frame_budget_bytes, frame_bytes, workers, held_frames)?;
    let (give, take) = frame_permit_channel(permits);

    tracing::info!(
        permits,
        frame_bytes,
        budget_mib = frame_budget_bytes / (1 << 20),
        ceiling_mib = (permits * frame_bytes) / (1 << 20),
        "frame buffer budget",
    );

    let sink = match avds {
        Some(path) => {
            let meta = avds_meta(&info, planes);
            let stream = path.stream(&meta)?;
            let sink = GrainSink::spawn(stream);
            Some(sink)
        },
        None => None,
    };

    let frames = decode_thread.start(take);
    let prefix = tune::tune_before_workers(planes, &info, &frames, permits, progress.tuning);

    let (staged_tx, staged_rx) = crossbeam_channel::bounded::<u64>(1);
    let (recycle_tx, recycle_rx) = crossbeam_channel::bounded::<av_denoise::Planes>(8 * workers);
    let worker_planes = tune::worker_options(planes);
    let worker_settings = WorkerSettings::for_run(workers, timing_report, shared_device);
    let grain_tx = sink.as_ref().map(|sink| &sink.sender);
    let (job_tx, worker_handles, output_rx) = spawn_workers(
        &worker_planes,
        layout,
        workers,
        worker_settings,
        grain_tx,
        Some(&recycle_rx),
    );
    let coordinator_info = info.clone();
    let coordinator = spawn_coordinator(
        coordinator_info,
        output_rx,
        staged_rx,
        progress.denoising,
        give,
        Some(recycle_tx),
        output,
    );

    let feed = prefix.into_iter().chain(frames.iter());
    let dispatched = match layout.depth {
        Depth::Eight => dispatch::<u8>(feed, &info, &job_tx),
        Depth::Ten | Depth::Twelve => dispatch::<u16>(feed, &info, &job_tx),
        Depth::Sixteen => Err(anyhow::anyhow!(crate::y4m_format::SIXTEEN_UNSUPPORTED)),
        Depth::Float => Err(anyhow::anyhow!(FLOAT_UNSUPPORTED)),
    };

    // Closing the queue tells the workers there are no more scenes, and dropping the frame
    // channel frees a decode thread blocked on a send.
    drop(job_tx);
    drop(frames);

    let staged = dispatched.as_ref().ok().copied();

    // A closed channel means the coordinator failed, and it reports its own error when joined.
    if let Some(staged) = staged {
        let _ = staged_tx.send(staged);
    }

    drop(staged_tx);

    let workers_joined = join_workers(worker_handles);

    // Every worker has dropped its grain sender, so the sink ends once it has taken every scene.
    let sink_joined = sink.map(GrainSink::join).transpose();
    let coordinator_joined = coordinator
        .join()
        .map_err(|panic| anyhow::anyhow!("coordinator panicked: {panic:?}"))
        .and_then(|result| result);

    // The decode thread can wait on a permit until the coordinator exits and drops its
    // giving end, so it joins last.
    let decoder_joined = decode_thread.join();

    // Root causes come first. A sink error is a failed grain write, which fails the workers'
    // next send. A coordinator error is a failed write. A worker error only shows elsewhere as
    // the dispatcher's disconnect. Dispatch errors carry decode failures, which never make a
    // worker fail.
    //
    // Returning early drops the grain data file, which removes its temporary file.
    let (avds, worker_timings) = sink_joined
        .and_then(|output| coordinator_joined.map(|_| output))
        .and_then(|output| workers_joined.map(|timings| (output, timings)))
        .and_then(|joined| dispatched.map(|_| joined))
        .and_then(|joined| decoder_joined.map(|_| joined))?;

    if let Some(avds) = avds {
        let frames = staged.unwrap_or_default();
        avds.finish(frames)?;
    }

    let summary = RunSummary {
        wall: started.elapsed(),
        frames: staged.unwrap_or_default(),
        workers: worker_timings,
        per_worker_queues: workers > 1 && !worker_planes.deterministic,
    };

    Ok(summary)
}

/// Feeds decoded frames through the scene splitter into scene jobs.
///
/// Returns how many frames were staged.
pub fn dispatch<T: SourcePixel>(
    frames: impl Iterator<Item = FrameMsg>,
    info: &SourceInfo,
    jobs: &crossbeam_channel::Sender<SceneJob>,
) -> Result<u64, anyhow::Error> {
    let mut splitter = SceneSplitter::<T>::new(&info.details);
    let mut stager = Stager::new(jobs);

    for message in frames {
        let decoded = message?;
        let frame = T::from_decoded(decoded)
            .ok_or_else(|| anyhow::anyhow!("the decoder changed sample width mid-stream"))?;

        let released = splitter.push(frame);
        stage_decided(&mut stager, released, info.layout)?;
    }

    let tail = splitter.finish();
    stage_decided(&mut stager, tail, info.layout)?;

    let staged = stager.finish();

    if staged == 0 {
        anyhow::bail!("the input holds no decodable frames");
    }

    tracing::info!(staged, "every frame staged");

    Ok(staged)
}

fn stage_decided<T: SourcePixel>(
    stager: &mut Stager,
    decided: Vec<Decided<T>>,
    layout: FrameLayout,
) -> Result<(), anyhow::Error> {
    for frame in decided {
        let planes = T::to_planes(&frame.frame, layout)?;
        stager.stage(planes, frame.starts_scene)?;
    }

    Ok(())
}

/// What the grain data file says about a run of `planes` over the source `info` describes.
fn avds_meta(info: &SourceInfo, planes: &PlaneOptions) -> AvdsMeta {
    let layout = info.layout;
    let rate = info.details.frame_rate;
    let frame_rate = (*rate.numer() as u64, *rate.denom() as u64);
    let planes_measured = match planes.intent {
        ChannelIntent::LumaChroma => PlanesMeasured::LumaChroma,
        ChannelIntent::Luma | ChannelIntent::Chroma => PlanesMeasured::Luma,
    };
    let writer = format!("av-denoise {}", env!("CARGO_PKG_VERSION"));

    // A float source has no whole codes, so the grain fit has nothing to round to.
    let bit_depth = match layout.depth {
        Depth::Float => None,
        integer => Some(integer.bits() as u32),
    };

    AvdsMeta {
        writer,
        frame_rate,
        width: layout.width,
        height: layout.height,
        bit_depth,
        subsampling: layout.subsampling.chroma_layout(),
        chroma_siting: layout.chroma_siting,
        frames: 0,
        planes_measured,
    }
}

/// Joins every worker and gathers the timing they measured.
///
/// Logs each error or panic and returns the first.
fn join_workers(handles: Vec<WorkerJoin>) -> Result<Vec<WorkerTiming>, anyhow::Error> {
    let mut first_error = None;
    let mut timings = Vec::new();

    for (worker_id, handle) in handles.into_iter().enumerate() {
        let result = handle
            .join()
            .map_err(|panic| anyhow::anyhow!("worker panicked: {panic:?}"))
            .and_then(|result| result);

        let err = match result {
            Ok(timing) => {
                timings.push(timing);
                continue;
            },
            Err(err) => err,
        };

        tracing::error!(worker_id, error = %err, "worker failed");

        if first_error.is_none() {
            first_error = Some(err);
        }
    }

    first_error.map_or(Ok(timings), Err)
}
