use std::collections::VecDeque;
use std::thread;
use std::time::{Duration, Instant};

use av_denoise::{
    FrameLayout,
    PlanarDenoiser,
    PlaneOptions,
    Planes,
    SceneGrain,
    SharedDevice,
    push_needs_retry,
};

use super::coordinator::OutputMsg;
use super::report::{DEVICE_SAMPLE_EVERY, WorkerTiming};
use super::stage::SceneJob;

pub type WorkerJoin = thread::JoinHandle<Result<WorkerTiming, anyhow::Error>>;

/// Maximum recycled [Planes] buffers retained locally per worker.
const FREE_PLANES_CAP: usize = 8;

/// Acquires a [Planes] buffer from the worker's local free list, the coordinator's recycle
/// channel, or fresh allocation sized to `layout`.
fn acquire_planes(
    layout: FrameLayout,
    free_planes: &mut Vec<Planes>,
    recycle_rx: Option<&crossbeam_channel::Receiver<Planes>>,
) -> Planes {
    if let Some(planes) = free_planes.pop() {
        return planes;
    }

    if let Some(planes) = recycle_rx.and_then(|rx| rx.try_recv().ok()) {
        return planes;
    }

    Planes {
        y: Vec::with_capacity(layout.luma_bytes()),
        u: Vec::with_capacity(layout.chroma_bytes()),
        v: Vec::with_capacity(layout.chroma_bytes()),
    }
}

/// How workers share or split GPU devices across a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerPlacement {
    /// Every worker shares one GPU device, with per-worker queue lanes when supported.
    SharedDevice,
    /// Prefer per-worker queue lanes on one shared GPU device, falling back to a dedicated
    /// device per extra worker when the GPU exposes only one compute queue.
    SharedQueuesOrOwnDevice,
}

/// How each worker builds and measures its denoiser.
#[derive(Debug, Clone, Copy)]
pub struct WorkerSettings {
    /// Whether each worker samples its denoiser's device time.
    pub device_timing: bool,
    /// How workers share or split GPU devices.
    pub placement: WorkerPlacement,
}

impl WorkerSettings {
    /// The settings for a run of `workers` workers.
    ///
    /// With several workers and `shared_device` unset, workers share one device with per-worker
    /// queue lanes whenever the GPU exposes at least two compute queues, and fall back to a
    /// dedicated device per extra worker otherwise.
    pub fn for_run(workers: usize, timing_report: bool, shared_device: bool) -> Self {
        let placement = if workers > 1 && !shared_device {
            WorkerPlacement::SharedQueuesOrOwnDevice
        } else {
            WorkerPlacement::SharedDevice
        };

        Self {
            device_timing: timing_report,
            placement,
        }
    }
}

/// Spawns `workers` worker threads over one shared scene queue.
///
/// The queue is a rendezvous, so a scene is only offered when a worker is free and at most
/// `workers` scenes are ever in flight. Each worker sends a scene's grain on `grain` once the
/// scene is done. Returns the queue's sender, the join handles and the shared output channel the
/// workers emit denoised frames on.
pub fn spawn_workers(
    opts: &PlaneOptions,
    layout: FrameLayout,
    workers: usize,
    settings: WorkerSettings,
    grain: Option<&crossbeam_channel::Sender<SceneGrain>>,
    recycle: Option<&crossbeam_channel::Receiver<Planes>>,
) -> (
    crossbeam_channel::Sender<SceneJob>,
    Vec<WorkerJoin>,
    crossbeam_channel::Receiver<OutputMsg>,
) {
    let (job_tx, job_rx) = crossbeam_channel::bounded::<SceneJob>(0);
    let (output_tx, output_rx) = crossbeam_channel::unbounded::<OutputMsg>();
    let mut worker_handles: Vec<WorkerJoin> = Vec::with_capacity(workers);
    let lanes = if opts.deterministic { 1 } else { workers };
    let shared = SharedDevice::new(lanes);

    for worker_id in 0..workers {
        let opts = opts.clone();
        let output_tx = output_tx.clone();
        let job_rx = job_rx.clone();
        let shared = shared.clone();
        let channels = WorkerChannels {
            jobs: job_rx,
            output: output_tx,
            grain: grain.cloned(),
            recycle: recycle.cloned(),
        };

        let handle = thread::spawn(move || run_worker(worker_id, opts, layout, channels, settings, shared));
        worker_handles.push(handle);
    }

    // Dropping the original sender lets the channel close once every worker's clone is gone.
    drop(output_tx);

    (job_tx, worker_handles, output_rx)
}

/// The channels one worker reads scenes from and writes results to.
pub struct WorkerChannels {
    /// The shared scene queue.
    pub jobs: crossbeam_channel::Receiver<SceneJob>,
    /// Where denoised frames go.
    pub output: crossbeam_channel::Sender<OutputMsg>,
    /// Where each scene's grain goes, `None` when the run keeps no grain.
    pub grain: Option<crossbeam_channel::Sender<SceneGrain>>,
    /// Recycled [Planes] buffers returned by the coordinator after writing output frames.
    pub recycle: Option<crossbeam_channel::Receiver<Planes>>,
}

/// Denoises every scene this worker claims, sending each scene's grain as the scene finishes.
///
/// Returns where the worker's time went.
pub fn run_worker(
    worker_id: usize,
    opts: PlaneOptions,
    layout: FrameLayout,
    channels: WorkerChannels,
    settings: WorkerSettings,
    shared: SharedDevice,
) -> Result<WorkerTiming, anyhow::Error> {
    let WorkerChannels {
        jobs,
        output: output_tx,
        grain,
        recycle,
    } = channels;

    let started = Instant::now();
    let mut setup = Duration::ZERO;
    let mut idle = Duration::ZERO;

    let mut denoiser_slot: Option<PlanarDenoiser> = None;
    let mut free_planes: Vec<Planes> = Vec::with_capacity(FREE_PLANES_CAP);

    loop {
        let waiting = Instant::now();
        let next = jobs.recv();
        idle += waiting.elapsed();

        let Ok(job) = next else {
            break;
        };

        if denoiser_slot.is_none() {
            let building = Instant::now();
            let mut denoiser = match settings.placement {
                WorkerPlacement::SharedDevice => {
                    PlanarDenoiser::create_on_lane(&opts, layout, &shared, worker_id)?
                },
                WorkerPlacement::SharedQueuesOrOwnDevice => {
                    PlanarDenoiser::create_on_lane_or_own(&opts, layout, &shared, worker_id)?
                },
            };

            if settings.device_timing {
                denoiser.sample_device_time(DEVICE_SAMPLE_EVERY);
            }

            setup += building.elapsed();
            denoiser_slot = Some(denoiser);
        }

        let denoiser = denoiser_slot
            .as_mut()
            .expect("denoiser exists after the check above");

        tracing::debug!(worker_id, scene_idx = job.scene_idx, "worker started scene");

        // Indices of pushed but not yet emitted frames, in push order.
        let mut pending: VecDeque<u64> = VecDeque::new();
        let mut first_frame = None;

        // Nothing is received straight after a push, because that would clamp the 2-deep pending
        // pipeline to depth 1 and put the GPU readback in the next push's critical path.
        // `push_with_drain` drains on QueueFull and `flush_worker` drains the tail instead.
        for frame in job.frames {
            first_frame.get_or_insert(frame.global_idx);
            push_with_drain(
                denoiser,
                &mut pending,
                frame.global_idx,
                frame.planes,
                layout,
                &mut free_planes,
                recycle.as_ref(),
                &output_tx,
            )?;
        }

        // The denoiser is reused across scenes, so flushing here stops a temporal window
        // spanning two of them.
        flush_worker(
            denoiser,
            &mut pending,
            layout,
            &mut free_planes,
            recycle.as_ref(),
            &output_tx,
        )?;

        let drained = denoiser.drain_grain_chunks()?;
        let measured = !drained.luma.is_empty() || !drained.chroma.is_empty();
        if let (Some(first_frame), Some(grain)) = (first_frame, grain.as_ref())
            && measured
        {
            let scene = SceneGrain {
                first_frame,
                chunks: drained.luma,
                chroma_chunks: drained.chroma,
            };
            grain
                .send(scene)
                .map_err(|_| anyhow::anyhow!("grain writer disconnected"))?;
        }
    }

    let planes = denoiser_slot
        .as_mut()
        .map(PlanarDenoiser::timing)
        .unwrap_or_default();
    let accelerator = denoiser_slot.as_ref().map(PlanarDenoiser::selected_accelerator);
    let timing = WorkerTiming {
        wall: started.elapsed(),
        setup,
        idle,
        planes,
        accelerator,
    };

    Ok(timing)
}

/// Pushes one frame, emitting the oldest pending output into a recycled [Planes] buffer and
/// retrying when the queue is full.
#[expect(
    clippy::too_many_arguments,
    reason = "push_with_drain coordinates denoiser, pending indices, frame planes, recycling pools, and output channel"
)]
pub fn push_with_drain(
    denoiser: &mut PlanarDenoiser,
    pending: &mut VecDeque<u64>,
    global_idx: u64,
    planes: Planes,
    layout: FrameLayout,
    free_planes: &mut Vec<Planes>,
    recycle_rx: Option<&crossbeam_channel::Receiver<Planes>>,
    output_tx: &crossbeam_channel::Sender<OutputMsg>,
) -> Result<(), anyhow::Error> {
    pending.push_back(global_idx);

    let push_result = denoiser.push(&planes);

    if push_needs_retry(push_result)? {
        let mut dst = acquire_planes(layout, free_planes, recycle_rx);
        if denoiser.recv_into(&mut dst)? {
            let oldest_idx = pending
                .pop_front()
                .expect("pending has at least one entry on QueueFull recv");
            send_output(output_tx, oldest_idx, dst)?;
        } else if free_planes.len() < FREE_PLANES_CAP {
            free_planes.push(dst);
        }

        denoiser.push(&planes)?;
    }

    if free_planes.len() < FREE_PLANES_CAP {
        free_planes.push(planes);
    }

    Ok(())
}

pub fn send_output(
    output_tx: &crossbeam_channel::Sender<OutputMsg>,
    global_idx: u64,
    planes: Planes,
) -> Result<(), anyhow::Error> {
    output_tx
        .send(OutputMsg { global_idx, planes })
        .map_err(|_| anyhow::anyhow!("coordinator disconnected"))
}

/// Flushes the denoiser into recycled [Planes] buffers, emitting every remaining frame against its
/// pending index.
pub fn flush_worker(
    denoiser: &mut PlanarDenoiser,
    pending: &mut VecDeque<u64>,
    layout: FrameLayout,
    free_planes: &mut Vec<Planes>,
    recycle_rx: Option<&crossbeam_channel::Receiver<Planes>>,
    output_tx: &crossbeam_channel::Sender<OutputMsg>,
) -> Result<(), anyhow::Error> {
    let mut disconnected = false;

    denoiser.flush_into(
        || acquire_planes(layout, free_planes, recycle_rx),
        |denoised| {
            if disconnected {
                return;
            }

            if let Some(global_idx) = pending.pop_front() {
                let message = OutputMsg {
                    global_idx,
                    planes: denoised,
                };
                let did_send = output_tx.send(message).is_ok();

                if !did_send {
                    disconnected = true;
                }
            } else {
                tracing::warn!("worker emitted flushed frame with no pending global index");
            }
        },
    )?;

    if disconnected {
        anyhow::bail!("coordinator disconnected while flushing worker output");
    }

    Ok(())
}
