use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
#[cfg(test)]
use std::thread::ThreadId;

use super::fit::{CellSample, SceneFit, fit_scene};
use super::map::frame_sigma;

/// Inputs for fitting one channel of a prefetched window.
pub(super) struct ChannelJob {
    pub(super) sample_frames: Vec<Arc<[CellSample]>>,
    pub(super) readings: Arc<[f32]>,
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
    /// Whether any cell of the window read a level.
    pub(super) readable: bool,
}

/// A fit running on the prefetch worker ahead of its fold.
pub(super) struct PrefetchedFit {
    pub(super) centre: u64,
    /// The last frame of the window it reads.
    pub(super) last: u64,
    #[cfg(test)]
    pub(super) thread_id: ThreadId,
}

/// Persistent worker thread that runs prefetched window fits.
pub(super) struct PrefetchWorker {
    sender: Option<mpsc::Sender<PrefetchJob>>,
    receiver: mpsc::Receiver<WindowFit>,
    handle: Option<JoinHandle<()>>,
    #[cfg(test)]
    pub(super) thread_id: ThreadId,
}

impl PrefetchWorker {
    pub(super) fn spawn() -> Self {
        let (job_tx, job_rx) = mpsc::channel::<PrefetchJob>();
        let (result_tx, result_rx) = mpsc::channel::<WindowFit>();
        let handle = std::thread::Builder::new()
            .name("scene-prefetch".to_string())
            .spawn(move || {
                let mut scratch_samples: [Vec<CellSample>; 2] = [Vec::new(), Vec::new()];
                while let Ok(job) = job_rx.recv() {
                    let fitted = run_prefetch_job(&job, &mut scratch_samples);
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

fn run_prefetch_job(job: &PrefetchJob, scratch_samples: &mut [Vec<CellSample>; 2]) -> WindowFit {
    if job.channels.len() == 2 {
        let [scratch_first, scratch_second] = scratch_samples;
        let (first, second) = std::thread::scope(|scope| {
            let second_job = &job.channels[1];
            let limits = job.limits;
            let second_handle = scope.spawn(move || fit_prefetch_channel(second_job, scratch_second, limits));
            let first = fit_prefetch_channel(&job.channels[0], scratch_first, limits);
            let second = second_handle.join().expect("chroma prefetch fit thread panicked");

            (first, second)
        });

        return WindowFit {
            fits: vec![first.0, second.0],
            sigmas: [first.1, second.1],
            readable: first.2 || second.2,
        };
    }

    let mut fits = Vec::with_capacity(job.channels.len());
    let mut sigmas = [0.0_f32; 2];
    let mut readable = false;

    for (channel, channel_job) in job.channels.iter().enumerate() {
        let (fit, sigma, channel_readable) =
            fit_prefetch_channel(channel_job, &mut scratch_samples[0], job.limits);
        fits.push(fit);
        sigmas[channel] = sigma;
        readable |= channel_readable;
    }

    WindowFit {
        fits,
        sigmas,
        readable,
    }
}

fn fit_prefetch_channel(
    channel_job: &ChannelJob,
    scratch_samples: &mut Vec<CellSample>,
    limits: (f32, f32),
) -> (SceneFit, f32, bool) {
    scratch_samples.clear();
    let total: usize = channel_job.sample_frames.iter().map(|slice| slice.len()).sum();
    scratch_samples.reserve(total);
    for frame_samples in &channel_job.sample_frames {
        scratch_samples.extend_from_slice(frame_samples);
    }

    fit_channel_window(scratch_samples, &channel_job.readings, limits)
}

/// The scene fit of one channel's `samples` and the frame sigma of its centre's `readings`.
pub(super) fn fit_channel_window(
    samples: &[CellSample],
    readings: &[f32],
    limits: (f32, f32),
) -> (SceneFit, f32, bool) {
    let fit = fit_scene(samples, limits);
    let sigma = frame_sigma(&fit, readings, limits);
    let readable = samples.iter().any(|sample| sample.level.is_finite());

    (fit, sigma, readable)
}
