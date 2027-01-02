use std::sync::mpsc;
use std::thread::JoinHandle;
#[cfg(test)]
use std::thread::ThreadId;

use super::calibrate::{
    CalibrationSnapshot,
    SPATIAL_ENERGY_FLOOR,
    SpatialCalibrator,
    estimate_r_coarse,
    frame_calm_weight,
    spatial_energy,
};
use super::fit::{CellSample, SceneFit, SceneFitScratch, fit_scene_with_hint};
use super::map::frame_sigma_from_triplets;
use super::window::{CellHistory, CutHistory, window_sample_slices_in};
use crate::noise::NOISE_WINDOW_RADIUS;

/// Pre-extracted per-channel frame data transferred from the readback thread to the worker.
pub(super) struct RawChannelFrame {
    pub(super) raw_sampled: Vec<f32>,
    pub(super) sigma_cells: Vec<[f32; 3]>,
}

/// Commands queued FIFO to the persistent scene prefetch worker.
pub(super) enum WorkerCmd {
    IngestFrame {
        frame: u64,
        channels: Vec<RawChannelFrame>,
        cut: Option<bool>,
        limits: (f32, f32),
    },
    FitWindow {
        centre: u64,
        last: u64,
        limits: (f32, f32),
    },
    Reset,
}

/// Commands queued FIFO from the primary worker to its channel-1 helper thread.
enum HelperCmd {
    Ingest {
        frame: u64,
        raw: RawChannelFrame,
        is_cut: bool,
        limits: (f32, f32),
    },
    Fit {
        centre: u64,
        scene_first: u64,
        scene_last: u64,
        limits: (f32, f32),
    },
    Reset,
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
    /// Per-channel calibration snapshots computed strictly within `scene_first..=scene_last`.
    pub(super) calibrations: Vec<CalibrationSnapshot>,
}

/// A fit running on the prefetch worker ahead of its fold.
pub(super) struct PrefetchedFit {
    pub(super) centre: u64,
    /// The last frame of the window it reads.
    pub(super) last: u64,
    /// Set when a frame at or below `last` is overwritten after the fit was submitted.
    pub(super) stale: bool,
    #[cfg(test)]
    pub(super) thread_id: ThreadId,
}

/// Result of fitting one channel's window: `(fit, sigma, persist_sigma, calm_weight, readable)`.
type ChannelFitResult = (SceneFit, f32, f32, f32, bool);

/// Stateful actor owning channel 1's cell history, calibrator, and fit scratch.
struct ChannelHelperActor {
    cmd_rx: mpsc::Receiver<HelperCmd>,
    result_tx: mpsc::Sender<(ChannelFitResult, CalibrationSnapshot)>,
    recycle_tx: mpsc::SyncSender<RawChannelFrame>,
    cells: CellHistory,
    calibrator: SpatialCalibrator,
    scratch_samples: Vec<CellSample>,
    fit_scratch: SceneFitScratch,
}

impl ChannelHelperActor {
    fn new(
        columns: u32,
        rows: u32,
        history_frames: usize,
        cmd_rx: mpsc::Receiver<HelperCmd>,
        result_tx: mpsc::Sender<(ChannelFitResult, CalibrationSnapshot)>,
        recycle_tx: mpsc::SyncSender<RawChannelFrame>,
    ) -> Self {
        Self {
            cmd_rx,
            result_tx,
            recycle_tx,
            cells: CellHistory::new(columns, rows, history_frames),
            calibrator: SpatialCalibrator::new(),
            scratch_samples: Vec::new(),
            fit_scratch: SceneFitScratch::new(),
        }
    }

    fn run(mut self) {
        while let Ok(cmd) = self.cmd_rx.recv() {
            match cmd {
                HelperCmd::Ingest {
                    frame,
                    raw,
                    is_cut,
                    limits,
                } => {
                    ingest_channel(
                        frame,
                        raw,
                        is_cut,
                        limits,
                        &mut self.cells,
                        &mut self.calibrator,
                        &self.recycle_tx,
                    );
                },
                HelperCmd::Fit {
                    centre,
                    scene_first,
                    scene_last,
                    limits,
                } => {
                    let fitted = fit_owned_channel(
                        centre,
                        scene_first,
                        scene_last,
                        &self.cells,
                        &self.calibrator,
                        limits,
                        &mut self.scratch_samples,
                        &mut self.fit_scratch,
                    );
                    if self.result_tx.send(fitted).is_err() {
                        break;
                    }
                },
                HelperCmd::Reset => {
                    self.cells.clear();
                    self.calibrator.reset();
                },
            }
        }
    }
}

/// Persistent helper thread owning channel 1's cell history, calibrator, and fit scratch.
struct ChannelHelper {
    sender: Option<mpsc::Sender<HelperCmd>>,
    receiver: mpsc::Receiver<(ChannelFitResult, CalibrationSnapshot)>,
    handle: Option<JoinHandle<()>>,
    #[cfg(test)]
    thread_id: ThreadId,
}

impl ChannelHelper {
    fn spawn(
        columns: u32,
        rows: u32,
        history_frames: usize,
        recycle_tx: mpsc::SyncSender<RawChannelFrame>,
    ) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<HelperCmd>();
        let (result_tx, result_rx) = mpsc::channel::<(ChannelFitResult, CalibrationSnapshot)>();
        let actor = ChannelHelperActor::new(columns, rows, history_frames, cmd_rx, result_tx, recycle_tx);
        let handle = std::thread::Builder::new()
            .name("scene-prefetch-ch1".to_string())
            .spawn(move || actor.run())
            .expect("scene prefetch channel-1 helper spawns");
        #[cfg(test)]
        let thread_id = handle.thread().id();

        Self {
            sender: Some(cmd_tx),
            receiver: result_rx,
            handle: Some(handle),
            #[cfg(test)]
            thread_id,
        }
    }

    fn send(&self, cmd: HelperCmd) {
        if let Some(sender) = self.sender.as_ref() {
            let _ = sender.send(cmd);
        }
    }

    fn recv(&self) -> (ChannelFitResult, CalibrationSnapshot) {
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

/// Stateful actor owning channel 0, scene cuts, and an optional channel-1 helper.
struct PrefetchWorkerActor {
    cmd_rx: mpsc::Receiver<WorkerCmd>,
    result_tx: mpsc::Sender<WindowFit>,
    recycle_tx: mpsc::SyncSender<RawChannelFrame>,
    cells_ch0: CellHistory,
    calibrator_ch0: SpatialCalibrator,
    cuts: CutHistory,
    scratch_samples: Vec<CellSample>,
    fit_scratch_ch0: SceneFitScratch,
    helper: Option<ChannelHelper>,
}

impl PrefetchWorkerActor {
    fn new(
        columns: u32,
        rows: u32,
        history_frames: usize,
        cmd_rx: mpsc::Receiver<WorkerCmd>,
        result_tx: mpsc::Sender<WindowFit>,
        recycle_tx: mpsc::SyncSender<RawChannelFrame>,
        helper: Option<ChannelHelper>,
    ) -> Self {
        Self {
            cmd_rx,
            result_tx,
            recycle_tx,
            cells_ch0: CellHistory::new(columns, rows, history_frames),
            calibrator_ch0: SpatialCalibrator::new(),
            cuts: CutHistory::new(history_frames),
            scratch_samples: Vec::new(),
            fit_scratch_ch0: SceneFitScratch::new(),
            helper,
        }
    }

    fn run(mut self) {
        while let Ok(cmd) = self.cmd_rx.recv() {
            match cmd {
                WorkerCmd::IngestFrame {
                    frame,
                    channels,
                    cut,
                    limits,
                } => self.handle_ingest(frame, channels, cut, limits),
                WorkerCmd::FitWindow { centre, last, limits } => {
                    let fitted = self.handle_fit(centre, last, limits);
                    if self.result_tx.send(fitted).is_err() {
                        break;
                    }
                },
                WorkerCmd::Reset => self.handle_reset(),
            }
        }
    }

    fn handle_ingest(
        &mut self,
        frame: u64,
        mut channels: Vec<RawChannelFrame>,
        cut: Option<bool>,
        limits: (f32, f32),
    ) {
        let is_cut = cut.unwrap_or(false);
        if let Some(cut) = cut {
            self.cuts.record(frame, cut);
        }

        if let Some(channel_helper) = self.helper.as_ref()
            && channels.len() >= 2
        {
            let ch1 = channels.pop().expect("channel 1 frame exists");
            channel_helper.send(HelperCmd::Ingest {
                frame,
                raw: ch1,
                is_cut,
                limits,
            });
        }

        if let Some(ch0) = channels.pop() {
            ingest_channel(
                frame,
                ch0,
                is_cut,
                limits,
                &mut self.cells_ch0,
                &mut self.calibrator_ch0,
                &self.recycle_tx,
            );
        }
    }

    fn handle_fit(&mut self, centre: u64, last: u64, limits: (f32, f32)) -> WindowFit {
        let first = centre.saturating_sub(u64::from(NOISE_WINDOW_RADIUS));
        let scene_first = self.cuts.first_frame_after_cut(centre, first);
        let scene_last = self.cuts.last_frame_before_cut(centre, last);

        if let Some(channel_helper) = self.helper.as_ref() {
            channel_helper.send(HelperCmd::Fit {
                centre,
                scene_first,
                scene_last,
                limits,
            });
        }

        let (first_res, first_cal) = fit_owned_channel(
            centre,
            scene_first,
            scene_last,
            &self.cells_ch0,
            &self.calibrator_ch0,
            limits,
            &mut self.scratch_samples,
            &mut self.fit_scratch_ch0,
        );

        let Some(channel_helper) = self.helper.as_ref() else {
            return WindowFit {
                fits: vec![first_res.0],
                sigmas: [first_res.1, 0.0],
                persist_sigmas: [first_res.2, 0.0],
                calm_weight: first_res.3,
                readable: first_res.4,
                calibrations: vec![first_cal],
            };
        };

        let (second_res, second_cal) = channel_helper.recv();
        WindowFit {
            fits: vec![first_res.0, second_res.0],
            sigmas: [first_res.1, second_res.1],
            persist_sigmas: [first_res.2, second_res.2],
            calm_weight: first_res.3,
            readable: first_res.4 || second_res.4,
            calibrations: vec![first_cal, second_cal],
        }
    }

    fn handle_reset(&mut self) {
        self.cells_ch0.clear();
        self.calibrator_ch0.reset();
        self.cuts.clear();
        if let Some(channel_helper) = self.helper.as_ref() {
            channel_helper.send(HelperCmd::Reset);
        }
    }
}

/// Persistent worker thread owning channel 0, scene cuts, and an optional channel-1 helper.
pub(super) struct PrefetchWorker {
    sender: Option<mpsc::Sender<WorkerCmd>>,
    receiver: mpsc::Receiver<WindowFit>,
    handle: Option<JoinHandle<()>>,
    #[cfg(test)]
    pub(super) thread_id: ThreadId,
    #[cfg(test)]
    pub(super) helper_thread_id: Option<ThreadId>,
}

impl PrefetchWorker {
    pub(super) fn spawn(
        columns: u32,
        rows: u32,
        history_frames: usize,
        channels: usize,
        recycle_tx: mpsc::SyncSender<RawChannelFrame>,
    ) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (result_tx, result_rx) = mpsc::channel::<WindowFit>();
        let helper =
            (channels >= 2).then(|| ChannelHelper::spawn(columns, rows, history_frames, recycle_tx.clone()));
        #[cfg(test)]
        let helper_thread_id = helper.as_ref().map(|channel_helper| channel_helper.thread_id);

        let actor = PrefetchWorkerActor::new(
            columns,
            rows,
            history_frames,
            cmd_rx,
            result_tx,
            recycle_tx,
            helper,
        );
        let handle = std::thread::Builder::new()
            .name("scene-prefetch".to_string())
            .spawn(move || actor.run())
            .expect("scene prefetch worker spawns");
        #[cfg(test)]
        let thread_id = handle.thread().id();

        Self {
            sender: Some(cmd_tx),
            receiver: result_rx,
            handle: Some(handle),
            #[cfg(test)]
            thread_id,
            #[cfg(test)]
            helper_thread_id,
        }
    }

    pub(super) fn send(&self, cmd: WorkerCmd) {
        if let Some(sender) = self.sender.as_ref() {
            let _ = sender.send(cmd);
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

fn ingest_channel(
    frame: u64,
    raw: RawChannelFrame,
    is_cut: bool,
    limits: (f32, f32),
    cells: &mut CellHistory,
    calibrator: &mut SpatialCalibrator,
    recycle_tx: &mpsc::SyncSender<RawChannelFrame>,
) {
    let evicted_sigma = cells.record_sampled(frame, &raw.raw_sampled, raw.sigma_cells);
    if let Some(sampled) = cells.sampled_arc(frame) {
        calibrator.observe_frame(frame, &sampled, limits, is_cut);
    }

    let recycled = RawChannelFrame {
        raw_sampled: raw.raw_sampled,
        sigma_cells: evicted_sigma.unwrap_or_default(),
    };
    let _ = recycle_tx.try_send(recycled);
}

#[expect(
    clippy::too_many_arguments,
    reason = "fitting one owned channel passes bounds, history, calibrator, limits, and reusable scratch"
)]
fn fit_owned_channel(
    centre: u64,
    scene_first: u64,
    scene_last: u64,
    cells: &CellHistory,
    calibrator: &SpatialCalibrator,
    limits: (f32, f32),
    scratch_samples: &mut Vec<CellSample>,
    fit_scratch: &mut SceneFitScratch,
) -> (ChannelFitResult, CalibrationSnapshot) {
    let alpha_spatial = calibrator.alpha_spatial_in_window(scene_first, scene_last, || {
        cells
            .sampled_arc(centre)
            .map_or(1.0, |samples| estimate_r_coarse(&samples, limits))
    });
    let scene_calm_sigma = calibrator.calm_sigma_in_window(scene_first, scene_last);
    let calibration = CalibrationSnapshot {
        alpha_spatial,
        scene_calm_sigma,
    };

    let sample_frames = window_sample_slices_in(centre, cells, scene_first, scene_last);
    scratch_samples.clear();
    let total: usize = sample_frames.iter().map(|slice| slice.len()).sum();
    scratch_samples.reserve(total);
    for frame_samples in &sample_frames {
        scratch_samples.extend_from_slice(frame_samples);
    }

    let centre_samples = cells.sampled_arc(centre).expect("the centre is recorded");
    let sigma_cells = cells.sigma_cells(centre).expect("the centre is recorded");
    let calm_weight = frame_calm_weight(&centre_samples, limits);
    let (fit, spatial_hint) =
        fit_scene_with_hint(scratch_samples, limits, calibration, calm_weight, fit_scratch);
    let sigma = frame_sigma_from_triplets(&fit, sigma_cells);
    let persist_sigma = sigma.max(spatial_hint);
    let readable = scratch_samples
        .iter()
        .any(|sample| sample.level.is_finite() || spatial_energy(sample) > SPATIAL_ENERGY_FLOOR);

    ((fit, sigma, persist_sigma, calm_weight, readable), calibration)
}
