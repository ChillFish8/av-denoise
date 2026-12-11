#![cfg_attr(not(test), expect(dead_code, reason = "CubeCL legacy removed in Wave 4"))]

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::kernels::{copy_words, egress_f32, egress_words, ingest_f32, ingest_words};
use super::{BLOCK_1D, CubePlane, MAX_GRID_1D, SampleFormat};

/// Where an ingest writes, as a slot of an interleaved ring.
pub(crate) struct IngestTarget<'a> {
    pub ring: &'a Handle,
    pub ring_len: usize,
    pub offset: u32,
    pub pixels: u32,
    pub channels: u32,
    /// The offset added to every f32 sample. Integer formats ignore it.
    pub bias: f32,
}

/// The handle bound for plane `index`, falling back to `placeholder` for planes the kernel never reads.
fn plane_or<'a>(planes: &[CubePlane<'a>], index: usize, placeholder: &'a Handle) -> &'a Handle {
    match planes.get(index) {
        Some(plane) => plane.handle(),
        None => placeholder,
    }
}

fn grid(pixels: u32) -> (CubeCount, u32) {
    let groups = pixels.div_ceil(BLOCK_1D).clamp(1, MAX_GRID_1D);
    let total_threads = groups * BLOCK_1D;
    (CubeCount::new_1d(groups), total_threads)
}

/// Queues the ingest of `planes` into one ring slot.
///
/// The caller has validated `planes` against the engine's geometry.
pub(crate) fn ingest(
    client: &Client,
    planes: &[CubePlane<'_>],
    format: SampleFormat,
    placeholder: &Handle,
    target: IngestTarget<'_>,
) {
    let (count, total_threads) = grid(target.pixels);
    let plane_0 = plane_or(planes, 0, placeholder);
    let plane_1 = plane_or(planes, 1, placeholder);
    let ring = unsafe { BufferArg::from_raw_parts(target.ring.clone(), target.ring_len) };

    match format {
        SampleFormat::F32 => {
            let plane_len = target.pixels as usize;

            unsafe {
                ingest_f32::launch_unchecked(
                    client,
                    count,
                    CubeDim::new_1d(BLOCK_1D),
                    BufferArg::from_raw_parts(plane_0.clone(), plane_len),
                    BufferArg::from_raw_parts(plane_1.clone(), plane_len),
                    ring,
                    target.offset,
                    target.bias,
                    target.pixels,
                    target.channels,
                    total_threads,
                );
            }
        },
        SampleFormat::U8 | SampleFormat::U16 { .. } => {
            let samples_per_word = format.samples_per_word();
            let words = target.pixels.div_ceil(samples_per_word) as usize;
            let max = format.max_value();

            unsafe {
                ingest_words::launch_unchecked(
                    client,
                    count,
                    CubeDim::new_1d(BLOCK_1D),
                    BufferArg::from_raw_parts(plane_0.clone(), words),
                    BufferArg::from_raw_parts(plane_1.clone(), words),
                    ring,
                    max,
                    target.offset,
                    target.pixels,
                    target.channels,
                    samples_per_word,
                    total_threads,
                );
            }
        },
    }
}

/// A finished interleaved f32 frame to write out.
pub(crate) struct EgressSource<'a> {
    pub frame: &'a Handle,
    pub pixels: u32,
    pub channels: u32,
    /// The offset subtracted from every f32 sample. Integer formats ignore it.
    pub bias: f32,
}

/// Queues the write of `source` into `planes`.
///
/// The caller has validated `planes` against the engine's geometry.
pub(crate) fn egress(
    client: &Client,
    source: EgressSource<'_>,
    planes: &[CubePlane<'_>],
    format: SampleFormat,
    placeholder: &Handle,
) {
    let frame_len = (source.pixels * source.channels) as usize;
    let frame = unsafe { BufferArg::from_raw_parts(source.frame.clone(), frame_len) };
    let plane_0 = plane_or(planes, 0, placeholder);
    let plane_1 = plane_or(planes, 1, placeholder);

    match format {
        SampleFormat::F32 => {
            let (count, total_threads) = grid(source.pixels);
            let plane_len = source.pixels as usize;

            unsafe {
                egress_f32::launch_unchecked(
                    client,
                    count,
                    CubeDim::new_1d(BLOCK_1D),
                    frame,
                    BufferArg::from_raw_parts(plane_0.clone(), plane_len),
                    BufferArg::from_raw_parts(plane_1.clone(), plane_len),
                    source.bias,
                    source.pixels,
                    source.channels,
                    total_threads,
                );
            }
        },
        SampleFormat::U8 | SampleFormat::U16 { .. } => {
            let samples_per_word = format.samples_per_word();
            let words = source.pixels.div_ceil(samples_per_word);
            let (count, total_threads) = grid(words);
            let max = format.max_value();
            let word_len = words as usize;

            unsafe {
                egress_words::launch_unchecked(
                    client,
                    count,
                    CubeDim::new_1d(BLOCK_1D),
                    frame,
                    BufferArg::from_raw_parts(plane_0.clone(), word_len),
                    BufferArg::from_raw_parts(plane_1.clone(), word_len),
                    max,
                    source.pixels,
                    source.channels,
                    samples_per_word,
                    words,
                    total_threads,
                );
            }
        },
    }
}

/// Copies the first `words` 4-byte words of `source` into `destination` on the device.
pub(crate) fn copy_words_into(client: &Client, source: &Handle, destination: &Handle, words: usize) {
    let (count, total_threads) = grid(words as u32);

    unsafe {
        copy_words::launch_unchecked(
            client,
            count,
            CubeDim::new_1d(BLOCK_1D),
            BufferArg::from_raw_parts(source.clone(), words),
            BufferArg::from_raw_parts(destination.clone(), words),
            words as u32,
            total_threads,
        );
    }
}
