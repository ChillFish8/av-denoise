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
