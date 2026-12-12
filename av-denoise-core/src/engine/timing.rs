use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

#[cfg(test)]
use super::EngineTiming;
use crate::gpu::{GpuClient, GpuError, PendingSpan};
use crate::tune::{TuneLedger, TunePhase};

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
/// A sampled frame records non-blocking GPU timestamp spans and drains them as the GPU completes.
/// A device without timestamp queries samples nothing and never substitutes host wall-clock time.
/// Nothing is sampled while an attached tuning ledger is out of its idle phase or while an outer
/// timed span is already active on this thread.
pub(crate) struct DeviceTimer {
    /// One frame in this many is sampled. Zero samples none.
    every: u32,
    /// Whether the device supports GPU timestamp queries.
    has_timestamps: bool,
    ledger: Option<Arc<TuneLedger>>,
    frames: u64,
    sampling: bool,
    /// Whether the current frame has recorded a device span yet.
    frame_recorded: bool,
    total: Duration,
    sampled_frames: u64,
    /// Ended async spans waiting for GPU completion.
    pending: VecDeque<PendingSpan>,
}

impl Default for DeviceTimer {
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
            pending: VecDeque::new(),
        }
    }
}

impl DeviceTimer {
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
    pub(crate) fn set_ledger(&mut self, ledger: Option<Arc<TuneLedger>>) {
        self.ledger = ledger;
    }

    /// Starts a frame, drains completed async spans, and decides whether its work is sampled.
    pub(crate) fn begin_frame(&mut self) {
        self.drain_ready();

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
    #[cfg(test)]
    pub(crate) fn record(&mut self, duration: Duration) {
        if !self.has_timestamps {
            return;
        }

        self.mark_frame_recorded();
        self.total += duration;
    }

    /// Queues an ended async timestamp span for deferred collection.
    pub(crate) fn push_pending(&mut self, span: PendingSpan) {
        if !self.has_timestamps {
            return;
        }

        self.mark_frame_recorded();
        self.pending.push_back(span);
    }

    fn mark_frame_recorded(&mut self) {
        if !self.frame_recorded {
            self.frame_recorded = true;
            self.sampled_frames += 1;
        }
    }

    /// Collects any leading pending spans that have already finished on the GPU.
    fn drain_ready(&mut self) {
        while let Some(front) = self.pending.front_mut() {
            match front.try_finish() {
                Ok(Some(duration)) => {
                    self.total += duration;
                    self.pending.pop_front();
                },
                Ok(None) => break,
                Err(error) => {
                    tracing::warn!(%error, "reading an async GPU timestamp failed");
                    self.pending.pop_front();
                },
            }
        }
    }

    /// Flushes and waits for every pending span, then returns total device time and sampled frames.
    pub(crate) fn settle(&mut self) -> (Duration, u64) {
        while let Some(span) = self.pending.pop_front() {
            match span.finish() {
                Ok(duration) => self.total += duration,
                Err(error) => {
                    tracing::warn!(%error, "settling an async GPU timestamp failed");
                },
            }
        }

        (self.total, self.sampled_frames)
    }

    #[cfg(test)]
    pub(crate) fn timing(&self) -> EngineTiming {
        EngineTiming {
            device_time: self.total,
            device_samples: self.sampled_frames,
        }
    }
}

/// Code that keeps a [DeviceTimer] for the frames it runs.
pub(crate) trait DeviceTimed {
    fn device_timer(&mut self) -> &mut DeviceTimer;
}

/// Runs `work` on `target`, inside a GPU timestamp span when the current frame is sampled.
///
/// Returns untimed when the device lacks timestamp queries, when a profile span is already active
/// on this thread, or when starting the timestamp span fails.
pub(crate) fn timed<T, O>(client: &GpuClient, target: &mut T, work: impl FnOnce(&mut T) -> O) -> O
where
    T: DeviceTimed,
{
    if !client.has_timestamps() {
        target.device_timer().set_has_timestamps(false);
        return work(target);
    }

    let sampling = target.device_timer().is_sampling();
    if !sampling {
        return work(target);
    }

    let Some(_guard) = ProfileGuard::enter() else {
        return work(target);
    };

    let span = match client.begin_async_span() {
        Ok(Some(span)) => span,
        Ok(None) => return work(target),
        Err(GpuError::TimestampsUnsupported) => {
            target.device_timer().set_has_timestamps(false);
            return work(target);
        },
        Err(error) => {
            tracing::warn!(%error, "starting an async GPU timestamp span failed");
            return work(target);
        },
    };

    let outcome = work(target);

    match span.end() {
        Ok(pending) => target.device_timer().push_pending(pending),
        Err(error) => {
            tracing::warn!(%error, "ending an async GPU timestamp span failed");
        },
    }

    outcome
}
