use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread::{self, ThreadId};
use std::time::Duration;

use ash::vk;

use super::queue::{QueueRole, backend_error};
use super::{Core, VulkanBackend, lock};
use crate::gpu::GpuError;

/// The queries one profile writes, its start and its end.
const QUERIES: u32 = 2;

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
                let created = create_pool(&core.device.device)?;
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
    #[cfg(test)]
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
pub(crate) fn elapsed_between(start: u64, end: u64, valid_bits: u32, period: f32) -> Duration {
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

fn create_pool(device: &ash::Device) -> Result<vk::QueryPool, GpuError> {
    let create_info = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(QUERIES);

    // SAFETY: the create info is valid for this device.
    let created = unsafe { device.create_query_pool(&create_info, None) };
    created.map_err(|error| backend_error("create a timestamp query pool", error))
}
