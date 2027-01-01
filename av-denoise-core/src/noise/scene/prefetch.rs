use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
#[cfg(test)]
use std::thread::ThreadId;

use super::calibrate::{CalibrationSnapshot, SPATIAL_ENERGY_FLOOR, frame_calm_weight, spatial_energy};
use super::fit::{CellSample, SceneFit, SceneFitScratch, fit_scene_with_hint};
use super::map::frame_sigma;

/// Inputs for fitting one channel of a prefetched window.
pub(super) struct ChannelJob {
    pub(super) sample_frames: Vec<Arc<[CellSample]>>,
    pub(super) centre_samples: Arc<[CellSample]>,
    pub(super) readings: Arc<[f32]>,
    pub(super) calibration: CalibrationSnapshot,
}

/// Inputs of one prefetched window fit across all active channels.
pub(super) struct PrefetchJob {
    pub(super) channels: Vec<ChannelJob>,
    pub(super) limits: (f32, f32),
}

/// What the fit of one window gave across all active channels.
pub(super) struct WindowFit {
    pub(super) fits: Vec<SceneFit>,
    /// The frame sigmas of the window's centre, normalised so 1 is 255 codes.
    pub(super) sigmas: [f32; 2],
    /// CPU-only persistence/spatial `sigma_hint` per channel, floored by plausible spatial grain.
    pub(super) persist_sigmas: [f32; 2],
    /// Channel 0's calm weight in `0.0..=1.0` at the window's centre.
    pub(super) calm_weight: f32,
    /// Whether any cell of the window read a temporal or spatial level.
    pub(super) readable: bool,
}

/// A fit running on the prefetch worker ahead of its fold.
pub(super) struct PrefetchedFit {
    pub(super) centre: u64,
    /// The last frame of the window it reads.
    pub(super) last: u64,
    /// The per-channel calibration snapshots used by the in-flight job.
    pub(super) cal_snapshots: Vec<CalibrationSnapshot>,
    #[cfg(test)]
    pub(super) thread_id: ThreadId,
}

/// Result of fitting one channel's window: `(fit, sigma, persist_sigma, calm_weight, readable)`.
type ChannelFitResult = (SceneFit, f32, f32, f32, bool);

/// Persistent helper thread for parallel channel-1 chroma fits.
struct ChannelHelper {
    sender: Option<mpsc::Sender<(ChannelJob, (f32, f32))>>,
    receiver: mpsc::Receiver<ChannelFitResult>,
    handle: Option<JoinHandle<()>>,
    #[cfg(test)]
    thread_id: ThreadId,
}

impl ChannelHelper {
    fn spawn() -> Self {
        let (job_tx, job_rx) = mpsc::channel::<(ChannelJob, (f32, f32))>();
        let (result_tx, result_rx) = mpsc::channel::<ChannelFitResult>();
        let handle = std::thread::Builder::new()
            .name("scene-prefetch-ch1".to_string())
            .spawn(move || {
                let mut scratch_samples: Vec<CellSample> = Vec::new();
                let mut fit_scratch = SceneFitScratch::new();
                while let Ok((channel_job, limits)) = job_rx.recv() {
                    let fitted =
                        fit_prefetch_channel(&channel_job, &mut scratch_samples, &mut fit_scratch, limits);
                    if result_tx.send(fitted).is_err() {
                        break;
                    }
                }
            })
            .expect("scene prefetch channel-1 helper spawns");
        #[cfg(test)]
        let thread_id = handle.thread().id();

        Self {
            sender: Some(job_tx),
            receiver: result_rx,
            handle: Some(handle),
            #[cfg(test)]
            thread_id,
        }
    }

    fn submit(&self, job: ChannelJob, limits: (f32, f32)) {
        if let Some(sender) = self.sender.as_ref() {
            let _ = sender.send((job, limits));
        }
    }

    fn recv(&self) -> ChannelFitResult {
        self.receiver
            .recv()
            .expect("chroma prefetch helper thread panicked")
    }
}

impl Drop for ChannelHelper {
    fn drop(&mut self) {
        drop(self.sender.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Persistent worker thread that runs prefetched window fits.
pub(super) struct PrefetchWorker {
    sender: Option<mpsc::Sender<PrefetchJob>>,
    receiver: mpsc::Receiver<WindowFit>,
    handle: Option<JoinHandle<()>>,
    #[cfg(test)]
    pub(super) thread_id: ThreadId,
    #[cfg(test)]
    pub(super) helper_thread_id: Option<ThreadId>,
}

impl PrefetchWorker {
    pub(super) fn spawn(channels: usize) -> Self {
        let (job_tx, job_rx) = mpsc::channel::<PrefetchJob>();
        let (result_tx, result_rx) = mpsc::channel::<WindowFit>();
        let mut helper = (channels >= 2).then(ChannelHelper::spawn);
        #[cfg(test)]
        let helper_thread_id = helper.as_ref().map(|channel_helper| channel_helper.thread_id);
        let handle = std::thread::Builder::new()
            .name("scene-prefetch".to_string())
            .spawn(move || {
                let mut scratch_samples: Vec<CellSample> = Vec::new();
                let mut fit_scratch = SceneFitScratch::new();
                while let Ok(job) = job_rx.recv() {
                    let fitted = run_prefetch_job(job, &mut scratch_samples, &mut fit_scratch, &mut helper);
                    if result_tx.send(fitted).is_err() {
                        break;
                    }
                }
            })
            .expect("scene prefetch worker spawns");
        #[cfg(test)]
        let thread_id = handle.thread().id();

        Self {
            sender: Some(job_tx),
            receiver: result_rx,
            handle: Some(handle),
            #[cfg(test)]
            thread_id,
            #[cfg(test)]
            helper_thread_id,
        }
    }

    pub(super) fn submit(&self, job: PrefetchJob) {
        if let Some(sender) = self.sender.as_ref() {
            let _ = sender.send(job);
        }
    }

    pub(super) fn wait(&self, centre: u64) -> Result<WindowFit, anyhow::Error> {
        let message = format!("the scene fit of stream frame {centre} panicked");
        let received = self.receiver.recv();

        received.map_err(|_| anyhow::anyhow!(message))
    }
}

impl Drop for PrefetchWorker {
    fn drop(&mut self) {
        drop(self.sender.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn run_prefetch_job(
    job: PrefetchJob,
    scratch_samples: &mut Vec<CellSample>,
    fit_scratch: &mut SceneFitScratch,
    helper: &mut Option<ChannelHelper>,
) -> WindowFit {
    if job.channels.len() == 2 {
        let mut channels = job.channels.into_iter();
        let first_job = channels.next().expect("channel 0 job exists");
        let second_job = channels.next().expect("channel 1 job exists");
        let channel_helper = helper.get_or_insert_with(ChannelHelper::spawn);
        channel_helper.submit(second_job, job.limits);

        let first = fit_prefetch_channel(&first_job, scratch_samples, fit_scratch, job.limits);
        let second = channel_helper.recv();

        return WindowFit {
            fits: vec![first.0, second.0],
            sigmas: [first.1, second.1],
            persist_sigmas: [first.2, second.2],
            calm_weight: first.3,
            readable: first.4 || second.4,
        };
    }

    let mut fits = Vec::with_capacity(job.channels.len());
    let mut sigmas = [0.0_f32; 2];
    let mut persist_sigmas = [0.0_f32; 2];
    let mut calm_weight = 0.0_f32;
    let mut readable = false;

    for (channel, channel_job) in job.channels.iter().enumerate() {
        let (fit, sigma, persist_sigma, ch_calm, channel_readable) =
            fit_prefetch_channel(channel_job, scratch_samples, fit_scratch, job.limits);
        fits.push(fit);
        sigmas[channel] = sigma;
        persist_sigmas[channel] = persist_sigma;
        if channel == 0 {
            calm_weight = ch_calm;
        }
        readable |= channel_readable;
    }

    WindowFit {
        fits,
        sigmas,
        persist_sigmas,
        calm_weight,
        readable,
    }
}

fn fit_prefetch_channel(
    channel_job: &ChannelJob,
    scratch_samples: &mut Vec<CellSample>,
    fit_scratch: &mut SceneFitScratch,
    limits: (f32, f32),
) -> (SceneFit, f32, f32, f32, bool) {
    scratch_samples.clear();
    let total: usize = channel_job.sample_frames.iter().map(|slice| slice.len()).sum();
    scratch_samples.reserve(total);
    for frame_samples in &channel_job.sample_frames {
        scratch_samples.extend_from_slice(frame_samples);
    }

    fit_channel_window(
        scratch_samples,
        &channel_job.centre_samples,
        &channel_job.readings,
        limits,
        channel_job.calibration,
        fit_scratch,
    )
}

/// The scene fit of one channel's `samples` and the frame sigma of its centre's `readings`.
pub(super) fn fit_channel_window(
    samples: &[CellSample],
    centre_samples: &[CellSample],
    readings: &[f32],
    limits: (f32, f32),
    calibration: CalibrationSnapshot,
    fit_scratch: &mut SceneFitScratch,
) -> (SceneFit, f32, f32, f32, bool) {
    let calm_weight = frame_calm_weight(centre_samples, limits);
    let (fit, spatial_hint) = fit_scene_with_hint(samples, limits, calibration, calm_weight, fit_scratch);
    let sigma = frame_sigma(&fit, readings, limits);
    let persist_sigma = sigma.max(spatial_hint);
    let readable = samples
        .iter()
        .any(|sample| sample.level.is_finite() || spatial_energy(sample) > SPATIAL_ENERGY_FLOOR);

    (fit, sigma, persist_sigma, calm_weight, readable)
}
