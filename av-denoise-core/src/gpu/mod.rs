#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg(test)]
mod arena;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod cast;
#[cfg(test)]
pub(crate) mod parity;
pub(crate) mod shader_index;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod zero;

#[cfg(test)]
pub(crate) mod tests;

#[cfg(all(test, feature = "metal"))]
pub(crate) use av_gpu_client::test_support::metal;
#[cfg(all(test, feature = "vulkan"))]
pub(crate) use av_gpu_client::test_support::vulkan;
pub use av_gpu_client::*;

#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) use self::cast::cast_slot_f16;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub use self::zero::zero_words;

/// Rounds `words` up so the next slot's byte offset meets `alignment_bytes`.
#[cfg(any(test, feature = "bench-api"))]
pub fn aligned_slot_words(words: u32, alignment_bytes: u64) -> u32 {
    let words_per_boundary = alignment_bytes.div_ceil(WORD_BYTES).max(1) as u32;

    words.next_multiple_of(words_per_boundary)
}
