use super::PATCH_SIZE;
use crate::engine::MAX_GRID_1D;
use crate::gpu::shader_index::{COLLAB_NORMALISE, COLLAB_ZERO_ACCUM};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES, check_channels};
use crate::noise::check_bytes;

/// Threads in one [COLLAB_ZERO_ACCUM] workgroup.
const ZERO_THREADS: u32 = 256;

/// Workgroup X dimension for [COLLAB_NORMALISE].
const NORMALISE_BLOCK_X: u32 = 32;

/// Workgroup Y dimension for [COLLAB_NORMALISE].
const NORMALISE_BLOCK_Y: u32 = 8;

const _: () = assert!(
    COLLAB_ZERO_ACCUM.workgroup[0] == ZERO_THREADS,
    "collab_zero_accum strides by the kernel's threads"
);
const _: () = assert!(
    COLLAB_NORMALISE.workgroup[0] == NORMALISE_BLOCK_X && COLLAB_NORMALISE.workgroup[1] == NORMALISE_BLOCK_Y,
    "collab_normalise runs on the kernel's 2D block"
);
const _: () = assert!(
    COLLAB_NORMALISE.push_bytes as usize == 2 * std::mem::size_of::<u32>(),
    "collab_normalise push constants carry frame_offset and output_offset_elems"
);

/// The accumulator ring of a collab pass, one region per ring frame.
pub struct CollabAccumulators<'a> {
    /// Every region's fixed-point weighted values, `channels` words per pixel.
    pub accum: &'a GpuBuffer,
    /// Every region's patch-weight map, one word per pixel.
    pub wsum: &'a GpuBuffer,
}

/// The frame a collab pass aggregates.
#[derive(Debug, Clone, Copy)]
pub struct CollabFrame {
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
    /// The channels of one pixel, 1 for luma and 2 for chroma.
    pub channels: u32,
}

impl CollabFrame {
    /// The pixels of one frame.
    pub fn pixels(&self) -> u32 {
        self.width * self.height
    }
}

/// The byte just past `pixels` pixels of `channels` words each, starting `frame_offset` pixels in.
fn region_end_bytes(frame_offset: u32, pixels: u32, channels: u32) -> u64 {
    let end_pixel = u64::from(frame_offset) + u64::from(pixels);
    end_pixel * u64::from(channels) * WORD_BYTES
}

/// Queues zeros over `pixels` pixels of both accumulators, starting `frame_offset` pixels in.
///
/// The `accum` region is `pixels * channels` words and the `wsum` region is `pixels` words. The
/// grid is capped at the 65,535 workgroup limit and the kernel strides past it.
pub(crate) fn run_collab_zero_accum(
    client: &GpuClient,
    accumulators: &CollabAccumulators,
    frame_offset: u32,
    pixels: u32,
    channels: u32,
) -> Result<(), GpuError> {
    let kernel = &COLLAB_ZERO_ACCUM;
    check_channels(kernel, channels)?;

    let accum_bytes = region_end_bytes(frame_offset, pixels, channels);
    let wsum_bytes = region_end_bytes(frame_offset, pixels, 1);
    let accum_range = accumulators.accum.whole();
    let wsum_range = accumulators.wsum.whole();
    check_bytes(kernel.name, "accum bytes", accum_bytes, accum_range)?;
    check_bytes(kernel.name, "wsum bytes", wsum_bytes, wsum_range)?;

    if pixels == 0 {
        return Ok(());
    }

    let words = pixels * channels;
    let groups = words.div_ceil(ZERO_THREADS).min(MAX_GRID_1D);
    let total_threads = groups * ZERO_THREADS;
    let spec = [pixels, channels, total_threads];
    let push = [frame_offset, 0_u32];
    let bindings = [
        accumulators.accum.range(0, accum_bytes),
        accumulators.wsum.range(0, wsum_bytes),
    ];
    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [groups, 1, 1],
    };

    client.dispatch(&launch)
}

/// Queues zeros over `pixels` pixels of `wsum`, leaving `accum` untouched.
///
/// Binds `wsum.whole()` and indexes `frame_offset` in the shader so odd frame sizes stay
/// aligned.
pub(crate) fn run_collab_zero_wsum(
    client: &GpuClient,
    accumulators: &CollabAccumulators,
    frame_offset: u32,
    pixels: u32,
) -> Result<(), GpuError> {
    let kernel = &COLLAB_ZERO_ACCUM;
    let wsum_bytes = region_end_bytes(frame_offset, pixels, 1);
    let wsum_range = accumulators.wsum.whole();
    check_bytes(kernel.name, "wsum bytes", wsum_bytes, wsum_range)?;

    if pixels == 0 {
        return Ok(());
    }

    let groups = pixels.div_ceil(ZERO_THREADS).min(MAX_GRID_1D);
    let total_threads = groups * ZERO_THREADS;
    let spec = [pixels, 1, total_threads];
    let push = [frame_offset, 1_u32];
    let bindings = [client.dummy_buffer().whole(), wsum_range];
    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [groups, 1, 1],
    };

    client.dispatch(&launch)
}

/// Queues the weighted mean of one accumulator region into `output` starting at
/// `output_offset_elems`, then zeroes its `accum`.
///
/// `frame_offset` is the region's first pixel. `kaiser` holds the 8 window taps the scatter
/// used. `output` receives one frame, `channels` words per pixel, starting at `output_offset_elems`
/// `f32` elements from the start of `output`. The region's `wsum` is left as it is, so the caller
/// clears it with [run_collab_zero_wsum] afterwards.
pub(crate) fn run_collab_normalise_at(
    client: &GpuClient,
    accumulators: &CollabAccumulators,
    kaiser: &GpuBuffer,
    output: &GpuBuffer,
    frame_offset: u32,
    output_offset_elems: u32,
    frame: CollabFrame,
) -> Result<(), GpuError> {
    let kernel = &COLLAB_NORMALISE;
    check_channels(kernel, frame.channels)?;

    let pixels = frame.pixels();
    let accum_bytes = region_end_bytes(frame_offset, pixels, frame.channels);
    let wsum_bytes = region_end_bytes(frame_offset, pixels, 1);
    let kaiser_bytes = u64::from(PATCH_SIZE) * WORD_BYTES;
    let output_end_elems = u64::from(output_offset_elems) + u64::from(pixels) * u64::from(frame.channels);
    let output_bytes = output_end_elems * WORD_BYTES;
    let accum_range = accumulators.accum.whole();
    let wsum_range = accumulators.wsum.whole();
    let kaiser_range = kaiser.whole();
    let output_range = output.whole();
    check_bytes(kernel.name, "accum bytes", accum_bytes, accum_range)?;
    check_bytes(kernel.name, "wsum bytes", wsum_bytes, wsum_range)?;
    check_bytes(kernel.name, "kaiser bytes", kaiser_bytes, kaiser_range)?;
    check_bytes(kernel.name, "output bytes", output_bytes, output_range)?;

    if pixels == 0 {
        return Ok(());
    }

    let spec = [frame.width, frame.height, frame.channels];
    let push = [frame_offset, output_offset_elems];
    let bindings = [
        accumulators.accum.range(0, accum_bytes),
        accumulators.wsum.range(0, wsum_bytes),
        kaiser.range(0, kaiser_bytes),
        output.range(0, output_bytes),
    ];
    let groups_x = frame.width.div_ceil(NORMALISE_BLOCK_X);
    let groups_y = frame.height.div_ceil(NORMALISE_BLOCK_Y);
    let launch = Launch {
        kernel,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [groups_x, groups_y, 1],
    };

    client.dispatch(&launch)
}

/// Queues the weighted mean of one accumulator region into `output` at element offset 0, then
/// zeroes its `accum`.
#[cfg(any(test, feature = "bench-api"))]
pub(crate) fn run_collab_normalise(
    client: &GpuClient,
    accumulators: &CollabAccumulators,
    kaiser: &GpuBuffer,
    output: &GpuBuffer,
    frame_offset: u32,
    frame: CollabFrame,
) -> Result<(), GpuError> {
    run_collab_normalise_at(client, accumulators, kaiser, output, frame_offset, 0, frame)
}
