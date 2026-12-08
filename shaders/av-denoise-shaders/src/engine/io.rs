use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{read_unchecked, write_unchecked};

/// Push constants for [copy_words].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CopyWordsParams {
    /// Number of 32-bit words to copy.
    pub words: u32,
    /// Threads in the whole dispatch, used as the loop stride.
    pub total_threads: u32,
}

/// Copies `words` 32-bit words from `src` into `dst`, bit for bit.
///
/// The loop is strided by `total_threads`, so a grid capped below the word count still covers it.
/// Reads and writes are unchecked, so `src` and `dst` must both hold at least `words` words.
#[spirv(compute(threads(256)))]
pub fn copy_words(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &CopyWordsParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] src: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] dst: &mut [u32],
) {
    let mut index = global_id.x;
    while index < params.words {
        let word = read_unchecked(src, index);
        write_unchecked(dst, index, word);
        index += params.total_threads;
    }
}

/// Push constants for [ingest_f32].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct IngestF32Params {
    /// The slot's first element in `ring`.
    pub offset: u32,
    /// Added to every sample.
    pub bias: f32,
}

/// Copies f32 planes into one interleaved ring slot, adding `bias` to every sample.
///
/// `channels` is one or two. A plane is only read when `channels` covers it, so an unused plane
/// can be a placeholder. Threads stride over pixels by `total_threads`.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn ingest_f32(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &IngestF32Params,
    #[spirv(spec_constant(id = 0))] pixels: u32,
    #[spirv(spec_constant(id = 1))] channels: u32,
    #[spirv(spec_constant(id = 2))] total_threads: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] plane_0: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] plane_1: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ring: &mut [f32],
) {
    let mut pixel = global_id.x;
    while pixel < pixels {
        let base = params.offset + pixel * channels;
        let sample_0 = read_unchecked(plane_0, pixel);
        write_unchecked(ring, base, sample_0 + params.bias);

        if channels > 1 {
            let sample_1 = read_unchecked(plane_1, pixel);
            write_unchecked(ring, base + 1, sample_1 + params.bias);
        }

        pixel += total_threads;
    }
}
