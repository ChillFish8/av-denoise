use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, ThreadId};
use std::time::Duration;

use ash::vk;

use super::queue::{QueueRole, backend_error};
use super::{Core, VulkanBackend, lock};
use crate::GpuError;

/// The queries one profile writes, its start and its end.
const QUERIES: u32 = 2;

/// Ring slots for non-blocking GPU timestamp spans.
const ASYNC_SPAN_SLOTS: usize = 64;

/// Total timestamp queries held by the async ring.
const ASYNC_QUERIES: u32 = (ASYNC_SPAN_SLOTS as u32) * QUERIES;

/// The timestamp query pool profiles share, made on first use.
///
/// Profiles on different threads take turns on the pool. A profile started inside another on the
/// same thread fails rather than waiting on itself.
pub(super) struct Timestamps {
    pool: Mutex<Option<vk::QueryPool>>,
    /// The thread running a profile, if one is.
    owner: Mutex<Option<ThreadId>>,
}

impl Timestamps {
    pub fn new() -> Timestamps {
        Timestamps {
            pool: Mutex::new(None),
            owner: Mutex::new(None),
        }
    }

    /// Destroys the query pool. The device must be idle.
    pub fn destroy(&mut self, device: &ash::Device) {
        let pool = self.pool.get_mut();
        let pool = pool.unwrap_or_else(PoisonError::into_inner);

        if let Some(pool) = pool.take() {
            // SAFETY: the device is idle, so no submission still writes to the pool.
            unsafe { device.destroy_query_pool(pool, None) };
        }
    }
}

/// A running profile. It holds the query pool until it stops or drops.
pub(crate) struct VulkanTimer<'a> {
    core: &'a Core,
    pool: vk::QueryPool,
    _turn: MutexGuard<'a, Option<vk::QueryPool>>,
}

impl VulkanBackend {
    /// Waits for every queued command, then has the next command start the profile's timestamps.
    pub(crate) fn start_timer(&self) -> Result<VulkanTimer<'_>, GpuError> {
        let core = &*self.core;
        if core.device.timestamp_valid_bits == 0 {
            return Err(GpuError::TimestampsUnsupported);
        }

        let current = thread::current().id();
        {
            let owner = lock(&core.timestamps.owner);
            if *owner == Some(current) {
                return Err(GpuError::NestedProfile);
            }
        }

        let mut turn = lock(&core.timestamps.pool);
        let pool = match *turn {
            Some(pool) => pool,
            None => {
                let created = create_pool(&core.device.device, QUERIES)?;
                *turn = Some(created);
                created
            },
        };

        {
            let mut owner = lock(&core.timestamps.owner);
            *owner = Some(current);
        }

        let timer = VulkanTimer {
            core,
            pool,
            _turn: turn,
        };

        self.sync()?;

        let device = &core.device.device;
        let mut state = lock(&core.state);
        core.record_unbarriered(&mut state, QueueRole::Compute, |command_buffer| {
            // SAFETY: the command buffer is recording under the lock, and the pool holds both
            // queries.
            unsafe { device.cmd_reset_query_pool(command_buffer, pool, 0, QUERIES) };
        })?;

        // The start stamp follows the next command's barrier, so that barrier is not timed. The
        // reset is ordered before it as both are query commands.
        let lane = core.queues.lane(QueueRole::Compute);
        state.recorders[lane].stamp_next_command(pool, 0);

        Ok(timer)
    }

    /// Whether a profile's start timestamp is still waiting for a command to write it.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn has_pending_start_stamp(&self) -> bool {
        let state = lock(&self.core.state);
        let lane = self.core.queues.lane(QueueRole::Compute);
        state.recorders[lane].has_start_stamp()
    }
}

impl VulkanTimer<'_> {
    /// Records the end timestamp, waits for it, and returns the time between the two stamps.
    pub(crate) fn stop(self) -> Result<Duration, GpuError> {
        let core = self.core;
        let device = &core.device.device;
        let pool = self.pool;

        let value = {
            let mut state = lock(&core.state);
            // A bottom-of-pipe stamp waits for every earlier command on the queue to finish, so it
            // needs no barrier. With no command in the window, the start stamp is written first.
            core.record_unbarriered(&mut state, QueueRole::Compute, |command_buffer| {
                // SAFETY: the command buffer is recording under the lock, and the query was reset
                // when the profile started.
                unsafe {
                    device.cmd_write_timestamp(
                        command_buffer,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        pool,
                        1,
                    );
                }
            })?;
            core.flush(&mut state)?
        };

        core.queues.wait(device, value)?;

        let mut stamps = [0_u64; QUERIES as usize];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        // SAFETY: both queries were written by a submission that has finished, and `stamps` holds
        // one 64-bit value per query.
        let fetched = unsafe { device.get_query_pool_results(pool, 0, &mut stamps, flags) };
        fetched.map_err(|error| backend_error("read the timestamps", error))?;

        let valid_bits = core.device.timestamp_valid_bits;
        let period = core.device.timestamp_period;
        let elapsed = elapsed_between(stamps[0], stamps[1], valid_bits, period);
        Ok(elapsed)
    }
}

impl Drop for VulkanTimer<'_> {
    fn drop(&mut self) {
        {
            let mut state = lock(&self.core.state);
            let lane = self.core.queues.lane(QueueRole::Compute);
            state.recorders[lane].cancel_start_stamp();
        }

        let mut owner = lock(&self.core.timestamps.owner);
        *owner = None;
    }
}

/// The time from `start` to `end`, keeping the low `valid_bits` of each stamp.
///
/// A counter that wraps once between the two stamps still gives the right answer. Each tick lasts
/// `period` nanoseconds.
pub fn elapsed_between(start: u64, end: u64, valid_bits: u32, period: f32) -> Duration {
    let mask = if valid_bits >= 64 {
        u64::MAX
    } else {
        (1_u64 << valid_bits) - 1
    };

    let ticks = end.wrapping_sub(start) & mask;
    let nanos = ticks as f64 * f64::from(period);
    let rounded = nanos.round() as u64;
    Duration::from_nanos(rounded)
}

/// One slot in the async timestamp ring.
#[derive(Copy, Clone, Default)]
struct AsyncSlot {
    in_use: bool,
    /// Timeline value of the latest command that touches this slot's queries.
    last_use: u64,
}

struct AsyncPoolState {
    pool: Option<vk::QueryPool>,
    slots: [AsyncSlot; ASYNC_SPAN_SLOTS],
    next: usize,
}

/// Ring-buffered timestamp queries for non-blocking span timing.
pub(super) struct AsyncTimestamps {
    state: Mutex<AsyncPoolState>,
}

impl AsyncTimestamps {
    pub fn new() -> AsyncTimestamps {
        let state = AsyncPoolState {
            pool: None,
            slots: [AsyncSlot::default(); ASYNC_SPAN_SLOTS],
            next: 0,
        };
        AsyncTimestamps {
            state: Mutex::new(state),
        }
    }

    /// Destroys the async query pool. The device must be idle.
    pub fn destroy(&mut self, device: &ash::Device) {
        let state = self.state.get_mut();
        let state = state.unwrap_or_else(PoisonError::into_inner);

        if let Some(pool) = state.pool.take() {
            // SAFETY: the device is idle, so no submission still writes to the pool.
            unsafe { device.destroy_query_pool(pool, None) };
        }
    }

    /// Checks out a retired slot and ensures the query pool exists.
    fn checkout(
        &self,
        device: &ash::Device,
        completed: u64,
    ) -> Result<Option<(vk::QueryPool, usize)>, GpuError> {
        let mut state = lock(&self.state);
        let pool = match state.pool {
            Some(pool) => pool,
            None => {
                let created = create_pool(device, ASYNC_QUERIES)?;
                state.pool = Some(created);
                created
            },
        };

        let start = state.next;
        let found = (0..ASYNC_SPAN_SLOTS).find_map(|offset| {
            let index = (start + offset) % ASYNC_SPAN_SLOTS;
            let slot = state.slots[index];
            let available = !slot.in_use && slot.last_use <= completed;
            available.then_some(index)
        });

        let Some(index) = found else {
            return Ok(None);
        };

        state.slots[index].in_use = true;
        state.next = (index + 1) % ASYNC_SPAN_SLOTS;
        Ok(Some((pool, index)))
    }

    /// Returns a slot to the ring after its last timeline value.
    fn release_slot(&self, slot: usize, timeline_value: u64) {
        let mut state = lock(&self.state);
        state.slots[slot].in_use = false;
        state.slots[slot].last_use = state.slots[slot].last_use.max(timeline_value);
    }
}

/// An active async Vulkan timestamp span whose start stamp has been recorded.
pub(crate) struct VulkanAsyncSpan {
    core: Arc<Core>,
    pool: vk::QueryPool,
    slot: usize,
    start_timeline: u64,
    active: bool,
}

impl VulkanBackend {
    /// Starts a non-blocking GPU timestamp span, or returns `None` when every slot is busy.
    pub(crate) fn begin_async_span(&self) -> Result<Option<VulkanAsyncSpan>, GpuError> {
        let core = &self.core;
        if core.device.timestamp_valid_bits == 0 {
            return Err(GpuError::TimestampsUnsupported);
        }

        let device = &core.device.device;
        let completed = core.queues.completed(device)?;
        let Some((pool, slot)) = core.async_timestamps.checkout(device, completed)? else {
            return Ok(None);
        };

        let mut span = VulkanAsyncSpan {
            core: Arc::clone(core),
            pool,
            slot,
            start_timeline: 0,
            active: true,
        };

        let start_query = (slot * QUERIES as usize) as u32;
        let start_timeline = {
            let mut state = lock(&core.state);
            core.record_unbarriered(&mut state, QueueRole::Compute, |command_buffer| {
                // SAFETY: the command buffer is recording under the lock, the pool holds both
                // queries, and the slot's previous commands have completed on the GPU.
                unsafe {
                    device.cmd_reset_query_pool(command_buffer, pool, start_query, QUERIES);
                    device.cmd_write_timestamp(
                        command_buffer,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        pool,
                        start_query,
                    );
                }
            })?
        };
        span.start_timeline = start_timeline;

        Ok(Some(span))
    }
}

impl VulkanAsyncSpan {
    /// Records the end timestamp without flushing or waiting and returns a pending span.
    pub(crate) fn end(mut self) -> Result<VulkanPendingSpan, GpuError> {
        let end_query = (self.slot * QUERIES as usize + 1) as u32;
        let device = &self.core.device.device;
        let timeline_value = {
            let mut state = lock(&self.core.state);
            self.core
                .record_unbarriered(&mut state, QueueRole::Compute, |command_buffer| {
                    // SAFETY: the command buffer is recording under the lock, and the query was
                    // reset when the span began.
                    unsafe {
                        device.cmd_write_timestamp(
                            command_buffer,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            self.pool,
                            end_query,
                        );
                    }
                })?
        };

        self.active = false;
        Ok(VulkanPendingSpan {
            core: Arc::clone(&self.core),
            pool: self.pool,
            slot: self.slot,
            timeline_value,
            resolved: false,
        })
    }
}

impl Drop for VulkanAsyncSpan {
    fn drop(&mut self) {
        if self.active {
            self.core
                .async_timestamps
                .release_slot(self.slot, self.start_timeline);
        }
    }
}

/// An ended async Vulkan timestamp span waiting for the GPU to finish writing its stamps.
pub(crate) struct VulkanPendingSpan {
    core: Arc<Core>,
    pool: vk::QueryPool,
    slot: usize,
    timeline_value: u64,
    resolved: bool,
}

impl VulkanPendingSpan {
    /// Reads the span duration if the GPU has finished it, without blocking.
    pub(crate) fn try_finish(&mut self) -> Result<Option<Duration>, GpuError> {
        if self.resolved {
            return Ok(None);
        }

        let completed = self.core.queues.completed(&self.core.device.device)?;
        if completed < self.timeline_value {
            return Ok(None);
        }

        let elapsed = self.read_results()?;
        self.resolved = true;
        self.core
            .async_timestamps
            .release_slot(self.slot, self.timeline_value);
        Ok(Some(elapsed))
    }

    /// Flushes if needed, waits for the span's GPU work, and returns the elapsed duration.
    pub(crate) fn finish(mut self) -> Result<Duration, GpuError> {
        self.core.wait_for(self.timeline_value)?;
        let elapsed = self.read_results()?;
        self.resolved = true;
        self.core
            .async_timestamps
            .release_slot(self.slot, self.timeline_value);
        Ok(elapsed)
    }

    fn read_results(&self) -> Result<Duration, GpuError> {
        let device = &self.core.device.device;
        let start_query = (self.slot * QUERIES as usize) as u32;
        let mut stamps = [0_u64; QUERIES as usize];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        // SAFETY: both queries were written by a submission that has finished, and `stamps` holds
        // one 64-bit value per query.
        let fetched = unsafe { device.get_query_pool_results(self.pool, start_query, &mut stamps, flags) };
        fetched.map_err(|error| backend_error("read the timestamps", error))?;

        let valid_bits = self.core.device.timestamp_valid_bits;
        let period = self.core.device.timestamp_period;
        let elapsed = elapsed_between(stamps[0], stamps[1], valid_bits, period);
        Ok(elapsed)
    }
}

impl Drop for VulkanPendingSpan {
    fn drop(&mut self) {
        if !self.resolved {
            self.core
                .async_timestamps
                .release_slot(self.slot, self.timeline_value);
        }
    }
}

fn create_pool(device: &ash::Device, count: u32) -> Result<vk::QueryPool, GpuError> {
    let create_info = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(count);

    // SAFETY: the create info is valid for this device.
    let created = unsafe { device.create_query_pool(&create_info, None) };
    created.map_err(|error| backend_error("create a timestamp query pool", error))
}
