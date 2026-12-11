use std::cell::Cell;
use std::sync::Arc;
use std::time::Duration;

use super::timing::EngineTiming;
use crate::gpu::{GpuClient, GpuError};
use crate::tune::{GpuTuneLedger, TunePhase};

thread_local! {
    /// Whether this thread is currently inside a [GpuClient::profile] span.
    static ACTIVE_PROFILE: Cell<bool> = const { Cell::new(false) };
}

/// Resets [ACTIVE_PROFILE] when a profiled span returns or unwinds.
struct ProfileGuard;

impl ProfileGuard {
    fn enter() -> Option<Self> {
        let already_active = ACTIVE_PROFILE.with(|active| active.replace(true));
        if already_active {
            return None;
        }

        Some(Self)
    }
}

impl Drop for ProfileGuard {
    fn drop(&mut self) {
        ACTIVE_PROFILE.with(|active| active.set(false));
    }
}

/// Samples the device time of one frame in every few on [GpuClient].
///
/// A sampled frame runs its GPU work inside synchronous GPU timestamp spans. A device without
/// timestamp queries samples nothing and never substitutes host wall-clock time. Nothing is
/// sampled while an attached tuning ledger is out of its idle phase or while an outer profile
/// span is already active on this thread.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by rust-gpu engine passes and tests")
)]
pub(crate) struct GpuDeviceTimer {
    /// One frame in this many is sampled. Zero samples none.
    every: u32,
    /// Whether the device supports GPU timestamp queries.
    has_timestamps: bool,
    ledger: Option<Arc<GpuTuneLedger>>,
    frames: u64,
    sampling: bool,
    /// Whether the current frame has recorded a device span yet.
    frame_recorded: bool,
    total: Duration,
    sampled_frames: u64,
}

impl Default for GpuDeviceTimer {
    fn default() -> Self {
        Self {
            every: 0,
            has_timestamps: true,
            ledger: None,
            frames: 0,
            sampling: false,
            frame_recorded: false,
            total: Duration::ZERO,
            sampled_frames: 0,
        }
    }
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by rust-gpu engine passes and tests")
)]
impl GpuDeviceTimer {
    /// Creates a timer configured with `client`'s timestamp query support.
    pub(crate) fn for_client(client: &GpuClient) -> Self {
        let has_timestamps = client.has_timestamps();

        Self {
            has_timestamps,
            ..Self::default()
        }
    }

    pub(crate) fn set_every(&mut self, every: u32) {
        self.every = every;
    }

    /// Latches whether the device supports GPU timestamp queries.
    pub(crate) fn set_has_timestamps(&mut self, supported: bool) {
        self.has_timestamps = supported;
    }

    /// Attaches the tuning ledger whose phase gates every span.
    pub(crate) fn set_ledger(&mut self, ledger: Option<Arc<GpuTuneLedger>>) {
        self.ledger = ledger;
    }

    /// Starts a frame and decides whether its work is sampled.
    pub(crate) fn begin_frame(&mut self) {
        let every = u64::from(self.every);
        let due = self.every > 0 && self.frames.is_multiple_of(every);
        self.sampling = due && self.has_timestamps;
        self.frame_recorded = false;
        self.frames += 1;
    }

    /// Whether the next span of the current frame is timed.
    pub(crate) fn is_sampling(&self) -> bool {
        if !self.sampling || !self.has_timestamps {
            return false;
        }

        let nested = ACTIVE_PROFILE.with(Cell::get);
        if nested {
            return false;
        }

        self.ledger
            .as_ref()
            .is_none_or(|ledger| ledger.phase() == TunePhase::Idle)
    }

    /// Stops sampling until the next frame starts, so tail work at the end of a stream is untimed.
    pub(crate) fn stop_sampling(&mut self) {
        self.sampling = false;
    }

    /// Keeps one device-timestamp span of the current frame's work.
    pub(crate) fn record(&mut self, duration: Duration) {
        if !self.has_timestamps {
            return;
        }

        if !self.frame_recorded {
            self.frame_recorded = true;
            self.sampled_frames += 1;
        }

        self.total += duration;
    }

    /// Returns the accumulated device time and sampled frame count.
    pub(crate) fn settle(&mut self) -> (Duration, u64) {
        (self.total, self.sampled_frames)
    }

    pub(crate) fn timing(&self) -> EngineTiming {
        EngineTiming {
            device_time: self.total,
            device_samples: self.sampled_frames,
        }
    }
}

/// Code that keeps a [GpuDeviceTimer] for the frames it runs.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by rust-gpu engine passes and tests")
)]
pub(crate) trait GpuDeviceTimed {
    fn gpu_device_timer(&mut self) -> &mut GpuDeviceTimer;
}

/// Runs `work` on `target`, inside a GPU timestamp span when the current frame is sampled.
///
/// Returns untimed when the device lacks timestamp queries, when a profile span is already active
/// on this thread, or when starting the timestamp span fails.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by rust-gpu engine passes and tests")
)]
pub(crate) fn gpu_timed<T, O>(client: &GpuClient, target: &mut T, work: impl FnOnce(&mut T) -> O) -> O
where
    T: GpuDeviceTimed,
{
    if !client.has_timestamps() {
        target.gpu_device_timer().set_has_timestamps(false);
        return work(target);
    }

    let sampling = target.gpu_device_timer().is_sampling();
    if !sampling {
        return work(target);
    }

    let Some(_guard) = ProfileGuard::enter() else {
        return work(target);
    };

    let mut pending_work = Some(work);
    let mut outcome = None;
    let profiled = client.profile(|_| {
        let run = pending_work.take().expect("the profiled work runs once");
        let result = run(target);
        outcome = Some(result);
        Ok(())
    });

    if let Some(run) = pending_work.take() {
        let result = run(target);
        outcome = Some(result);
    }

    match profiled {
        Ok(((), duration)) => target.gpu_device_timer().record(duration),
        Err(GpuError::TimestampsUnsupported) => target.gpu_device_timer().set_has_timestamps(false),
        Err(GpuError::NestedProfile) => {},
        Err(error) => {
            tracing::warn!(%error, "timing a GPU frame segment failed");
        },
    }

    outcome.expect("the work ran")
}
