use spirv_std::glam::UVec3;
use spirv_std::spirv;

use crate::helpers::{clamp_fast, read_unchecked, to_u32_fast, unroll, write_unchecked};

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

/// Push constants for [ingest_words].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct IngestWordsParams {
    /// The largest sample code.
    pub max: f32,
    /// The slot's first element in `ring`.
    pub offset: u32,
}

/// Normalises word-packed planes into one interleaved ring slot.
///
/// Each code is divided by `max`. `channels` is one or two. A plane is only read when `channels`
/// covers it, so an unused plane can be a placeholder.
///
/// A non-zero `single_pass` says the dispatch covers every pixel. Each thread then handles one
/// pixel at most and reads before its bounds check, with threads past the end reading the last
/// pixel, so the descriptors load ahead of any branch. This needs `pixels` to be at least 1.
/// Otherwise threads stride over pixels by `total_threads`, checking each pixel before reading it.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn ingest_words(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &IngestWordsParams,
    #[spirv(spec_constant(id = 0))] pixels: u32,
    #[spirv(spec_constant(id = 1))] channels: u32,
    #[spirv(spec_constant(id = 2))] samples_per_word: u32,
    #[spirv(spec_constant(id = 3))] total_threads: u32,
    #[spirv(spec_constant(id = 4))] single_pass: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] plane_0: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] plane_1: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ring: &mut [f32],
) {
    let layout = WordLayout::new(channels, samples_per_word);

    if single_pass != 0 {
        let pixel = global_id.x;
        let inside = pixel < pixels;
        let source = if inside { pixel } else { pixels - 1 };
        let codes = layout.unpack(plane_0, plane_1, source);

        if inside {
            let base = params.offset + pixel * channels;
            layout.normalise(ring, base, codes, params.max);
        }

        return;
    }

    let mut pixel = global_id.x;
    while pixel < pixels {
        let codes = layout.unpack(plane_0, plane_1, pixel);
        let base = params.offset + pixel * channels;
        layout.normalise(ring, base, codes, params.max);

        pixel += total_threads;
    }
}

/// How samples sit in the words of a word-packed plane.
#[derive(Copy, Clone)]
struct WordLayout {
    channels: u32,
    samples_per_word: u32,
    bits: u32,
}

impl WordLayout {
    #[inline(always)]
    fn new(channels: u32, samples_per_word: u32) -> Self {
        let bits = 32 / samples_per_word;
        Self {
            channels,
            samples_per_word,
            bits,
        }
    }

    /// The codes of `pixel` in both planes, the second being zero when `channels` is one.
    #[inline(always)]
    fn unpack(self, plane_0: &[u32], plane_1: &[u32], pixel: u32) -> (u32, u32) {
        let word = pixel / self.samples_per_word;
        let shift = (pixel % self.samples_per_word) * self.bits;
        let mask = (1 << self.bits) - 1;

        let code_0 = (read_unchecked(plane_0, word) >> shift) & mask;
        let code_1 = if self.channels > 1 {
            (read_unchecked(plane_1, word) >> shift) & mask
        } else {
            0
        };
        (code_0, code_1)
    }

    /// Writes `codes` divided by `max` into the ring at `base`.
    #[inline(always)]
    fn normalise(self, ring: &mut [f32], base: u32, codes: (u32, u32), max: f32) {
        write_unchecked(ring, base, codes.0 as f32 / max);

        if self.channels > 1 {
            write_unchecked(ring, base + 1, codes.1 as f32 / max);
        }
    }

    /// Quantises the pixels of `word` from `frame` and packs them, one packed word per plane.
    ///
    /// Lanes past the last pixel read the last pixel and pack as zero.
    #[inline(always)]
    fn pack(self, frame: &[f32], word: u32, pixels: u32, max: f32) -> (u32, u32) {
        let mut packed_0 = 0_u32;
        let mut packed_1 = 0_u32;

        unroll!(LANE in 0..4 => {
            if LANE < self.samples_per_word {
                let pixel = word * self.samples_per_word + LANE;
                let inside = pixel < pixels;
                let source = if inside { pixel } else { pixels - 1 };
                let base = source * self.channels;
                let shift = LANE * self.bits;

                let sample_0 = read_unchecked(frame, base);
                let code_0 = quantise(sample_0, max);
                let kept_0 = if inside { code_0 } else { 0 };
                packed_0 |= kept_0 << shift;

                if self.channels > 1 {
                    let sample_1 = read_unchecked(frame, base + 1);
                    let code_1 = quantise(sample_1, max);
                    let kept_1 = if inside { code_1 } else { 0 };
                    packed_1 |= kept_1 << shift;
                }
            }
        });

        (packed_0, packed_1)
    }

    #[inline(always)]
    fn store(self, plane_0: &mut [u32], plane_1: &mut [u32], word: u32, packed: (u32, u32)) {
        write_unchecked(plane_0, word, packed.0);

        if self.channels > 1 {
            write_unchecked(plane_1, word, packed.1);
        }
    }
}

/// Push constants for [egress_words].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct EgressWordsParams {
    /// The largest sample code.
    pub max: f32,
}

/// Quantises an interleaved f32 frame into word-packed planes.
///
/// Values are clamped between 0 and 1 and rounded to the nearest code up to `max`. Each thread
/// packs and writes whole words, so no two threads share a word. Lanes past the last pixel pack as
/// zero. A plane is only written when `channels` covers it, so an unused plane can be a
/// placeholder.
///
/// `samples_per_word` is at most 4. The lanes are unrolled and the driver folds away the ones a
/// word does not have. Lanes past the last pixel read the last pixel instead, so the lanes need no
/// branch. This needs `pixels` to be at least 1.
///
/// A non-zero `single_pass` says the dispatch covers every word. Each thread then handles one word
/// at most and reads before its bounds check, so the frame's descriptor loads ahead of any
/// branch. Otherwise threads stride over words by `total_threads`, checking each word before
/// reading it.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn egress_words(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &EgressWordsParams,
    #[spirv(spec_constant(id = 0))] pixels: u32,
    #[spirv(spec_constant(id = 1))] channels: u32,
    #[spirv(spec_constant(id = 2))] samples_per_word: u32,
    #[spirv(spec_constant(id = 3))] words: u32,
    #[spirv(spec_constant(id = 4))] total_threads: u32,
    #[spirv(spec_constant(id = 5))] single_pass: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] frame: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] plane_0: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] plane_1: &mut [u32],
) {
    let layout = WordLayout::new(channels, samples_per_word);

    if single_pass != 0 {
        let word = global_id.x;
        let packed = layout.pack(frame, word, pixels, params.max);

        if word < words {
            layout.store(plane_0, plane_1, word, packed);
        }

        return;
    }

    let mut word = global_id.x;
    while word < words {
        let packed = layout.pack(frame, word, pixels, params.max);
        layout.store(plane_0, plane_1, word, packed);

        word += total_threads;
    }
}

/// Rounds a sample clamped between 0 and 1 to the nearest code up to `max`.
#[inline(always)]
fn quantise(sample: f32, max: f32) -> u32 {
    let value = clamp_fast(sample, 0.0, 1.0);
    to_u32_fast(value * max + 0.5)
}

/// Push constants for [egress_f32].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct EgressF32Params {
    /// Subtracted from every sample.
    pub bias: f32,
}

/// Copies an interleaved f32 frame into f32 planes, subtracting `bias` from every sample.
///
/// Samples are not clamped. A plane is only written when `channels` covers it, so an unused plane
/// can be a placeholder. Threads stride over pixels by `total_threads`.
#[spirv(compute(threads(256)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn egress_f32(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &EgressF32Params,
    #[spirv(spec_constant(id = 0))] pixels: u32,
    #[spirv(spec_constant(id = 1))] channels: u32,
    #[spirv(spec_constant(id = 2))] total_threads: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] frame: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] plane_0: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] plane_1: &mut [f32],
) {
    let mut pixel = global_id.x;
    while pixel < pixels {
        let base = pixel * channels;
        let sample_0 = read_unchecked(frame, base);
        write_unchecked(plane_0, pixel, sample_0 - params.bias);

        if channels > 1 {
            let sample_1 = read_unchecked(frame, base + 1);
            write_unchecked(plane_1, pixel, sample_1 - params.bias);
        }

        pixel += total_threads;
    }
}
