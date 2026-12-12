use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{read_unchecked, write_unchecked};

/// Push constants for [pass_frame_plane].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct FramePlaneParams {
    /// The first value of the frame in `frames`.
    pub offset: u32,
    /// The pixels of the frame.
    pub pixels: u32,
}

/// Averages the channels of one interleaved frame into a single plane the pass reads.
///
/// The frame starts `offset` values into `frames` and holds `channels` values per pixel, 1 or 2. A
/// frame of one channel is copied as it is.
#[spirv(compute(threads(256)))]
pub fn pass_frame_plane(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &FramePlaneParams,
    #[spirv(spec_constant(id = 0))] channels: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] frames: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] plane: &mut [f32],
) {
    let pixel = global_id.x;
    if pixel >= params.pixels {
        return;
    }

    let first = params.offset + pixel * channels;
    let mut total = 0.0_f32;
    let mut channel = 0;

    loop {
        total += read_unchecked(frames, first + channel);
        channel += 1;

        if channel >= channels {
            break;
        }
    }

    let divisor = channels as f32;
    let average = total / divisor;
    write_unchecked(plane, pixel, average);
}
