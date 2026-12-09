use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{read_unchecked, sync_cube, unroll, write_unchecked};

/// The Immerkær lanes in each partial and each results row, one per channel.
const LANES: u32 = 2;

/// Width of one [nlm_noise_partial] workgroup.
const PARTIAL_BLOCK_X: u32 = 32;

/// Threads in one [nlm_noise_partial] workgroup.
const PARTIAL_THREADS: u32 = PARTIAL_BLOCK_X * 8;

/// Threads in the one [nlm_noise_reduce] workgroup.
const REDUCE_THREADS: u32 = 256;

/// Shared words of [nlm_noise_partial], one per lane of every thread.
const PARTIAL_SCRATCH: usize = (PARTIAL_THREADS * LANES) as usize;

/// Shared words of [nlm_noise_reduce], one per lane of every thread.
const REDUCE_SCRATCH: usize = (REDUCE_THREADS * LANES) as usize;

/// Push constants for [nlm_noise_partial].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NoisePartialParams {
    /// The ring frame to read.
    pub frame: u32,
}

/// The per-block stage of the Immerkær noise estimate.
///
/// Each interior pixel applies a 3x3 mask that cancels smooth content and leaves mostly noise. The
/// block sums the absolute responses of each channel into its own lane of the block's partials.
/// Border pixels, threads past the image and unused lanes add zero. Thread `l` sums lane `l` over
/// every thread in order.
///
/// `input` is an interleaved ring of `channels` samples per pixel, with `channels` one or two.
#[spirv(compute(threads(32, 8)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn nlm_noise_partial(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(push_constant)] params: &NoisePartialParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] partials: &mut [f32],
    #[spirv(workgroup)] scratch: &mut [f32; PARTIAL_SCRATCH],
) {
    let x = global_id.x;
    let y = global_id.y;
    let interior = (x >= 1) & (x < width - 1) & (y >= 1) & (y < height - 1);

    let mut responses = [0.0_f32; LANES as usize];
    if interior {
        let centre = (params.frame * height + y) * width + x;
        let mask = Mask {
            centre,
            width,
            channels,
        };

        unroll!(LANE in 0..2 => {
            if LANE < channels {
                responses[LANE as usize] = mask.response(input, LANE);
            }
        });
    }

    unroll!(LANE in 0..2 => {
        let magnitude = if LANE < channels {
            responses[LANE as usize].abs()
        } else {
            0.0
        };
        write_unchecked(scratch, thread_id * LANES + LANE, magnitude);
    });

    sync_cube();

    if thread_id < LANES {
        let cubes_x = width.div_ceil(PARTIAL_BLOCK_X);
        let cube_index = workgroup_id.y * cubes_x + workgroup_id.x;
        let total = sum_lane(scratch, thread_id, PARTIAL_THREADS);
        write_unchecked(partials, cube_index * LANES + thread_id, total);
    }
}

/// The 3x3 Immerkær mask around one pixel of an interleaved frame.
#[derive(Copy, Clone)]
struct Mask {
    /// The pixel index of the centre.
    centre: u32,
    width: u32,
    channels: u32,
}

impl Mask {
    /// The mask response of `lane`, four times the centre less twice the edges plus the corners.
    #[inline(always)]
    fn response(self, input: &[f32], lane: u32) -> f32 {
        let up = self.centre - self.width;
        let down = self.centre + self.width;

        let middle = self.sample(input, self.centre, lane);
        let left = self.sample(input, self.centre - 1, lane);
        let right = self.sample(input, self.centre + 1, lane);
        let above = self.sample(input, up, lane);
        let below = self.sample(input, down, lane);
        let up_left = self.sample(input, up - 1, lane);
        let up_right = self.sample(input, up + 1, lane);
        let down_left = self.sample(input, down - 1, lane);
        let down_right = self.sample(input, down + 1, lane);

        let edges = left + right + above + below;
        let corners = up_left + up_right + down_left + down_right;
        middle * 4.0 - edges * 2.0 + corners
    }

    #[inline(always)]
    fn sample(self, input: &[f32], pixel: u32, lane: u32) -> f32 {
        read_unchecked(input, pixel * self.channels + lane)
    }
}

/// Sums `lane` of the first `threads` lane pairs of `scratch`, in thread order.
///
/// `threads` is at least 1. The loop tests at the bottom so it compiles to a single back-edge.
#[inline(always)]
fn sum_lane<const N: usize>(scratch: &[f32; N], lane: u32, threads: u32) -> f32 {
    let mut total = 0.0_f32;
    let mut thread = 0;
    loop {
        total += read_unchecked(scratch, thread * LANES + lane);
        thread += 1;

        if thread >= threads {
            break;
        }
    }

    total
}

/// Push constants for [nlm_noise_reduce].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NoiseReduceParams {
    /// The results row to write.
    pub slot: u32,
    /// The partials to sum, one per block of [nlm_noise_partial].
    pub partials: u32,
}

/// The final stage of the Immerkær noise estimate.
///
/// A single workgroup sums every partial into the per-lane totals in row `slot` of `results`.
/// Thread `l` sums lane `l` over every thread in order. `partials` is at least 1.
///
/// Each thread reads its first partial from a clamped index before any bounds check, so the
/// descriptor loads once at the top. Threads with no partial drop that read.
#[spirv(compute(threads(256)))]
pub fn nlm_noise_reduce(
    #[spirv(local_invocation_index)] thread_id: u32,
    #[spirv(push_constant)] params: &NoiseReduceParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] partials: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] results: &mut [f32],
    #[spirv(workgroup)] scratch: &mut [f32; REDUCE_SCRATCH],
) {
    let count = params.partials;
    let first = thread_id.min(count - 1);
    let mut value_0 = read_unchecked(partials, first * LANES);
    let mut value_1 = read_unchecked(partials, first * LANES + 1);

    let mut sum_0 = 0.0_f32;
    let mut sum_1 = 0.0_f32;
    let mut partial = thread_id;
    loop {
        let inside = partial < count;
        sum_0 = if inside { sum_0 + value_0 } else { sum_0 };
        sum_1 = if inside { sum_1 + value_1 } else { sum_1 };
        partial += REDUCE_THREADS;

        if partial >= count {
            break;
        }

        value_0 = read_unchecked(partials, partial * LANES);
        value_1 = read_unchecked(partials, partial * LANES + 1);
    }

    write_unchecked(scratch, thread_id * LANES, sum_0);
    write_unchecked(scratch, thread_id * LANES + 1, sum_1);

    sync_cube();

    if thread_id < LANES {
        let total = sum_lane(scratch, thread_id, REDUCE_THREADS);
        write_unchecked(results, params.slot * LANES + thread_id, total);
    }
}
