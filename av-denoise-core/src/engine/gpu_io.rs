use super::{BLOCK_1D, MAX_GRID_1D, SampleFormat};
use crate::gpu::shader_index::{COPY_WORDS, EGRESS_F32, EGRESS_WORDS, INGEST_F32, INGEST_WORDS};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, Launch};

/// Where an ingest writes, as a slot of an interleaved ring.
pub struct GpuIngestTarget<'a> {
    pub ring: &'a GpuBuffer,
    pub offset: u32,
    pub pixels: u32,
    pub channels: u32,
    /// The offset added to every f32 sample. Integer formats ignore it.
    pub bias: f32,
}

/// A finished interleaved f32 frame to write out.
pub struct GpuEgressSource<'a> {
    pub frame: &'a GpuBuffer,
    pub pixels: u32,
    pub channels: u32,
    /// The offset subtracted from every f32 sample. Integer formats ignore it.
    pub bias: f32,
}

/// The buffer bound for plane `index`, falling back to `placeholder` for planes the kernel never touches.
fn plane_or<'a>(planes: &'a [GpuBuffer], index: usize, placeholder: &'a GpuBuffer) -> &'a GpuBuffer {
    match planes.get(index) {
        Some(plane) => plane,
        None => placeholder,
    }
}

/// The workgroup count and total thread count covering `threads` threads.
fn grid(threads: u32) -> (u32, u32) {
    let groups = threads.div_ceil(BLOCK_1D).clamp(1, MAX_GRID_1D);
    let total_threads = groups * BLOCK_1D;
    (groups, total_threads)
}

/// Fails unless `channels` is one or two, the only counts the I/O kernels handle.
fn check_channels(kernel: &KernelEntry, channels: u32) -> Result<(), GpuError> {
    if (1..=2).contains(&channels) {
        return Ok(());
    }

    Err(GpuError::ChannelCount {
        name: kernel.name,
        channels,
    })
}

/// Queues the ingest of `planes` into one ring slot.
///
/// The caller has validated `planes` against the engine's geometry. An empty frame queues nothing.
pub fn ingest(
    client: &GpuClient,
    planes: &[GpuBuffer],
    format: SampleFormat,
    placeholder: &GpuBuffer,
    target: GpuIngestTarget<'_>,
) -> Result<(), GpuError> {
    let kernel = match format {
        SampleFormat::F32 => &INGEST_F32,
        SampleFormat::U8 | SampleFormat::U16 { .. } => &INGEST_WORDS,
    };
    check_channels(kernel, target.channels)?;

    if target.pixels == 0 {
        return Ok(());
    }

    let (groups, total_threads) = grid(target.pixels);
    let plane_0 = plane_or(planes, 0, placeholder);
    let plane_1 = plane_or(planes, 1, placeholder);
    let bindings = [plane_0.whole(), plane_1.whole(), target.ring.whole()];

    match format {
        SampleFormat::F32 => {
            let spec = [target.pixels, target.channels, total_threads];
            let push = [target.offset, target.bias.to_bits()];
            let launch = Launch {
                kernel,
                spec: &spec,
                push: bytemuck::cast_slice(&push),
                bindings: &bindings,
                groups: [groups, 1, 1],
            };
            client.dispatch(&launch)
        },
        SampleFormat::U8 | SampleFormat::U16 { .. } => {
            let samples_per_word = format.samples_per_word();
            let max = format.max_value();
            let single_pass = u32::from(total_threads >= target.pixels);
            let spec = [
                target.pixels,
                target.channels,
                samples_per_word,
                total_threads,
                single_pass,
            ];
            let push = [max.to_bits(), target.offset];
            let launch = Launch {
                kernel,
                spec: &spec,
                push: bytemuck::cast_slice(&push),
                bindings: &bindings,
                groups: [groups, 1, 1],
            };
            client.dispatch(&launch)
        },
    }
}

/// Queues the write of `source` into `planes`.
///
/// The caller has validated `planes` against the engine's geometry. An empty frame queues nothing.
pub fn egress(
    client: &GpuClient,
    source: GpuEgressSource<'_>,
    planes: &[GpuBuffer],
    format: SampleFormat,
    placeholder: &GpuBuffer,
) -> Result<(), GpuError> {
    let kernel = match format {
        SampleFormat::F32 => &EGRESS_F32,
        SampleFormat::U8 | SampleFormat::U16 { .. } => &EGRESS_WORDS,
    };
    check_channels(kernel, source.channels)?;

    if source.pixels == 0 {
        return Ok(());
    }

    let plane_0 = plane_or(planes, 0, placeholder);
    let plane_1 = plane_or(planes, 1, placeholder);
    let bindings = [source.frame.whole(), plane_0.whole(), plane_1.whole()];

    match format {
        SampleFormat::F32 => {
            let (groups, total_threads) = grid(source.pixels);
            let spec = [source.pixels, source.channels, total_threads];
            let push = [source.bias.to_bits()];
            let launch = Launch {
                kernel,
                spec: &spec,
                push: bytemuck::cast_slice(&push),
                bindings: &bindings,
                groups: [groups, 1, 1],
            };
            client.dispatch(&launch)
        },
        SampleFormat::U8 | SampleFormat::U16 { .. } => {
            let samples_per_word = format.samples_per_word();
            let words = source.pixels.div_ceil(samples_per_word);
            let (groups, total_threads) = grid(words);
            let max = format.max_value();
            let single_pass = u32::from(total_threads >= words);
            let spec = [
                source.pixels,
                source.channels,
                samples_per_word,
                words,
                total_threads,
                single_pass,
            ];
            let push = [max.to_bits()];
            let launch = Launch {
                kernel,
                spec: &spec,
                push: bytemuck::cast_slice(&push),
                bindings: &bindings,
                groups: [groups, 1, 1],
            };
            client.dispatch(&launch)
        },
    }
}

/// Queues a copy of the first `words` 4-byte words of `source` into `destination`.
pub fn copy(
    client: &GpuClient,
    source: &GpuBuffer,
    destination: &GpuBuffer,
    words: usize,
) -> Result<(), GpuError> {
    let words = words as u32;
    let (groups, total_threads) = grid(words);
    let push = [words, total_threads];
    let launch = Launch {
        kernel: &COPY_WORDS,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[source.whole(), destination.whole()],
        groups: [groups, 1, 1],
    };
    client.dispatch(&launch)
}
