use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{read_unchecked, write_unchecked};

/// Fills a slice of the temporal-stats ring with zeroes.
///
/// A non-zero `single_pass` says the dispatch covers all `length` words, so each thread writes one
/// word at most. Otherwise threads stride over the words by `total_threads`.
#[spirv(compute(threads(256)))]
pub fn nlm_temporal_stats_zero(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0))] length: u32,
    #[spirv(spec_constant(id = 1))] total_threads: u32,
    #[spirv(spec_constant(id = 2))] single_pass: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] dst: &mut [f32],
) {
    let stride = Stride {
        length,
        total_threads,
        single_pass,
    };
    stride.zero(dst, global_id.x);
}

/// Fills a slice of the temporal-stats ring with zeroes when the frame pair it measured straddles a
/// scene cut.
///
/// Word `cut_word` of `pair_stats` is non-zero for a pair across a cut. The words are zeroed as
/// [nlm_temporal_stats_zero] does.
#[spirv(compute(threads(256)))]
pub fn nlm_temporal_stats_zero_on_cut(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0))] cut_word: u32,
    #[spirv(spec_constant(id = 1))] length: u32,
    #[spirv(spec_constant(id = 2))] total_threads: u32,
    #[spirv(spec_constant(id = 3))] single_pass: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] dst: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] pair_stats: &[u32],
) {
    let cut = read_unchecked(pair_stats, cut_word);
    if cut != 0 {
        let stride = Stride {
            length,
            total_threads,
            single_pass,
        };
        stride.zero(dst, global_id.x);
    }
}

/// How the threads of a dispatch share the words of a slice.
#[derive(Copy, Clone)]
struct Stride {
    /// The words in the slice.
    length: u32,
    /// The threads across the dispatch, which is also each thread's step between words.
    total_threads: u32,
    /// Non-zero when every word has its own thread, so no thread loops.
    single_pass: u32,
}

impl Stride {
    /// Writes zero to every word thread `first` covers.
    #[inline(always)]
    fn zero(self, dst: &mut [f32], first: u32) {
        let inside = first < self.length;
        if self.single_pass != 0 {
            if inside {
                write_unchecked(dst, first, 0.0);
            }

            return;
        }

        if !inside {
            return;
        }

        let mut index = first;
        loop {
            write_unchecked(dst, index, 0.0);
            index += self.total_threads;

            if index >= self.length {
                break;
            }
        }
    }
}
