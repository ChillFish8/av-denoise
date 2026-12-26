use std::f32::consts::SQRT_2;

use super::reading::{READING_WORDS, immerkaer_queries, sample_queries, sample_tags};
use super::select::{SELECT_CUBE_THREADS, SelectBatch};
use super::settings::{
    BLOCK_FIELDS,
    frame_block_count,
    frame_cube_count,
    frame_immerkaer_lanes,
    frame_immerkaer_tags,
    sample_lanes_per_block,
};
use super::spatial::{immerkaer_sigma_scale, partials_len};
use super::temporal::{min_static_blocks, temporal_stats_slot_len};
use super::{FrameGeometry, NOISE_BLOCK_1D, WORD_BYTES, check_bytes};
use crate::gpu::shader_index::{
    NOISE_BLOCK_ACCEPT_C1,
    NOISE_BLOCK_ACCEPT_C2,
    NOISE_BLOCK_DERIVE,
    NOISE_SAMPLE_FINISH_C1_T0_256,
    NOISE_SAMPLE_FINISH_C1_T0_1024,
    NOISE_SAMPLE_FINISH_C1_T1_256,
    NOISE_SAMPLE_FINISH_C1_T1_1024,
    NOISE_SAMPLE_FINISH_C2_T0_256,
    NOISE_SAMPLE_FINISH_C2_T0_1024,
    NOISE_SAMPLE_FINISH_C2_T1_256,
    NOISE_SAMPLE_FINISH_C2_T1_1024,
};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, check_channels};

/// The bindings of [NOISE_BLOCK_DERIVE].
const DERIVE_BINDINGS: u32 = 10;

/// The bindings of each block accept entry.
const ACCEPT_BINDINGS: u32 = 7;

/// The bindings of a finish entry that resolves only the immerkaer batch.
const FINISH_SPATIAL_BINDINGS: u32 = 3;

/// The bindings of a finish entry that also resolves the sample batch.
const FINISH_TEMPORAL_BINDINGS: u32 = 5;

/// The family name of the finish entries, used when no entry fits a launch.
const FINISH_NAME: &str = "noise_sample_finish";

/// One finish entry and the reading it is sized for.
pub(crate) struct FinishVariant {
    /// The channels of the plane.
    pub(crate) channels: u32,
    /// Whether the reading resolves a sample batch.
    pub(crate) temporal: bool,
    /// The entry sized for this reading, on its own workgroup size.
    pub(crate) kernel: &'static KernelEntry,
}

/// Every finish entry, one per reading and workgroup size production launches.
pub(crate) const FINISH_VARIANTS: [FinishVariant; 8] = [
    FinishVariant {
        channels: 1,
        temporal: false,
        kernel: &NOISE_SAMPLE_FINISH_C1_T0_256,
    },
    FinishVariant {
        channels: 1,
        temporal: false,
        kernel: &NOISE_SAMPLE_FINISH_C1_T0_1024,
    },
    FinishVariant {
        channels: 2,
        temporal: false,
        kernel: &NOISE_SAMPLE_FINISH_C2_T0_256,
    },
    FinishVariant {
        channels: 2,
        temporal: false,
        kernel: &NOISE_SAMPLE_FINISH_C2_T0_1024,
    },
    FinishVariant {
        channels: 1,
        temporal: true,
        kernel: &NOISE_SAMPLE_FINISH_C1_T1_256,
    },
    FinishVariant {
        channels: 1,
        temporal: true,
        kernel: &NOISE_SAMPLE_FINISH_C1_T1_1024,
    },
    FinishVariant {
        channels: 2,
        temporal: true,
        kernel: &NOISE_SAMPLE_FINISH_C2_T1_256,
    },
    FinishVariant {
        channels: 2,
        temporal: true,
        kernel: &NOISE_SAMPLE_FINISH_C2_T1_1024,
    },
];

const _: () = assert!(
    NOISE_BLOCK_DERIVE.workgroup[0] == NOISE_BLOCK_1D,
    "noise_block_derive runs one thread per cube or block"
);
const _: () = assert!(
    NOISE_BLOCK_DERIVE.binds_densely(DERIVE_BINDINGS),
    "noise_block_derive keeps every binding"
);
const _: () = {
    let entries = [&NOISE_BLOCK_ACCEPT_C1, &NOISE_BLOCK_ACCEPT_C2];
    let mut index = 0;
    while index < entries.len() {
        assert!(
            entries[index].workgroup[0] == SELECT_CUBE_THREADS,
            "noise_block_accept resolves on one select workgroup"
        );
        assert!(
            entries[index].binds_densely(ACCEPT_BINDINGS),
            "noise_block_accept never reads queries or tag ranges"
        );
        index += 1;
    }
};
const _: () = {
    let mut index = 0;
    while index < FINISH_VARIANTS.len() {
        let variant = &FINISH_VARIANTS[index];
        let expected = if variant.temporal {
            FINISH_TEMPORAL_BINDINGS
        } else {
            FINISH_SPATIAL_BINDINGS
        };
        assert!(
            variant.kernel.binds_densely(expected),
            "noise_sample_finish never reads queries, tag ranges or an unresolved batch"
        );
        index += 1;
    }
};

/// The finish entry for a reading of `channels` channels, with or without `temporal` stats, on
/// `cube_threads` threads.
pub(crate) fn finish_kernel(
    channels: u32,
    temporal: bool,
    cube_threads: u32,
) -> Result<&'static KernelEntry, GpuError> {
    let matching = FINISH_VARIANTS.iter().find(|variant| {
        let threads = variant.kernel.workgroup[0];
        variant.channels == channels && variant.temporal == temporal && threads == cube_threads
    });

    let Some(variant) = matching else {
        let variant = format!("{channels} channels, temporal {temporal}, {cube_threads} threads");
        return Err(GpuError::MissingVariant {
            name: FINISH_NAME,
            variant,
        });
    };

    Ok(variant.kernel)
}

/// The block accept entry for `channels` channels.
fn accept_kernel(channels: u32) -> &'static KernelEntry {
    if channels == 1 {
        &NOISE_BLOCK_ACCEPT_C1
    } else {
        &NOISE_BLOCK_ACCEPT_C2
    }
}

/// The buffers one slot's temporal sample is built in.
pub struct SampleScratch {
    /// [BLOCK_FIELDS](crate::noise::settings::BLOCK_FIELDS) values per block.
    pub(super) block_values: GpuBuffer,
    /// One flag word per block.
    pub(super) block_flags: GpuBuffer,
    /// Each block's kept sigma and accepted flag per channel, plus its correlation.
    pub(super) batch: SelectBatch,
}

impl SampleScratch {
    fn new(client: &GpuClient, geometry: FrameGeometry, channels: u32) -> Result<Self, GpuError> {
        let blocks = frame_block_count(geometry.width, geometry.height);
        let values_bytes = u64::from(blocks * BLOCK_FIELDS) * WORD_BYTES;
        let flags_bytes = u64::from(blocks) * WORD_BYTES;
        let tag_count = sample_tags(channels);
        let min_counts = vec![0_u32; tag_count as usize];
        let queries = sample_queries(channels);
        let lanes = sample_lanes_per_block(channels) * blocks;

        let block_values = client.alloc(values_bytes)?;
        let block_flags = client.alloc(flags_bytes)?;
        let batch = SelectBatch::new(client, lanes, &min_counts, &queries)?;

        Ok(Self {
            block_values,
            block_flags,
            batch,
        })
    }

    #[cfg(any(test, feature = "bench-api"))]
    pub fn block_values(&self) -> &GpuBuffer {
        &self.block_values
    }

    #[cfg(any(test, feature = "bench-api"))]
    pub fn block_flags(&self) -> &GpuBuffer {
        &self.block_flags
    }

    #[cfg(any(test, feature = "bench-api"))]
    pub fn batch(&self) -> &SelectBatch {
        &self.batch
    }
}

/// The batches and block scratch one plane's readings are built in.
pub struct ReadingScratch {
    /// The size of the plane's frames.
    geometry: FrameGeometry,
    /// The channels of the plane, one or two.
    channels: u32,
    /// Each Immerkær cube's sigmas and, with temporal stats, each candidate block's per-channel
    /// sigmas and texture.
    pub(super) immerkaer: SelectBatch,
    /// The block scratch and the sample batch, when temporal stats are measured.
    pub(super) sample: Option<SampleScratch>,
    /// The fewest accepted blocks a sample needs to reach the static fraction.
    min_accepted: u32,
}

impl ReadingScratch {
    /// The scratch of a plane of `geometry` and `channels`, as a noise state with or without
    /// `temporal` stats builds it.
    ///
    /// # Panics
    ///
    /// Panics on an empty frame.
    pub fn new(
        client: &GpuClient,
        geometry: FrameGeometry,
        channels: u32,
        temporal: bool,
    ) -> Result<Self, GpuError> {
        check_channels(&NOISE_BLOCK_DERIVE, channels)?;

        let lanes = frame_immerkaer_lanes(geometry.width, geometry.height, channels, temporal);
        let tag_count = frame_immerkaer_tags(channels, temporal);
        let min_counts = vec![0_u32; tag_count as usize];
        let queries = immerkaer_queries(temporal, channels);
        let immerkaer = SelectBatch::new(client, lanes, &min_counts, &queries)?;

        let sample = if temporal {
            let scratch = SampleScratch::new(client, geometry, channels)?;
            Some(scratch)
        } else {
            None
        };

        let blocks = frame_block_count(geometry.width, geometry.height);
        let min_accepted = min_static_blocks(blocks);

        Ok(Self {
            geometry,
            channels,
            immerkaer,
            sample,
            min_accepted,
        })
    }

    #[cfg(any(test, feature = "bench-api"))]
    pub fn immerkaer(&self) -> &SelectBatch {
        &self.immerkaer
    }

    #[cfg(any(test, feature = "bench-api"))]
    pub fn sample(&self) -> Option<&SampleScratch> {
        self.sample.as_ref()
    }

    fn temporal(&self) -> bool {
        self.sample.is_some()
    }

    fn blocks(&self) -> u32 {
        frame_block_count(self.geometry.width, self.geometry.height)
    }
}

/// The stats one slot's reading is read from, and the readings it is written to.
#[derive(Clone, Copy)]
pub struct ReadingViews<'a> {
    /// The slot's Immerkær partials.
    pub partials: BufferRange<'a>,
    /// The slot's temporal stats records, present exactly when the scratch has a sample.
    pub records: Option<BufferRange<'a>>,
    /// One reading of [READING_WORDS](crate::noise::reading::READING_WORDS) values per slot.
    pub readings: BufferRange<'a>,
}

/// Queues the reading of the stats in `views` into reading `slot`, returning how many launches
/// that took.
///
/// With temporal stats that is block derive, the immerkaer batch, block accept, the sample batch
/// and the finish, 9 launches. Without temporal stats it is block derive, the immerkaer batch and
/// the finish, 5 launches. The finish runs on `cube_threads` threads. Every view is checked before
/// the first launch.
pub fn queue_reading(
    client: &GpuClient,
    scratch: &ReadingScratch,
    views: ReadingViews<'_>,
    slot: u32,
    cube_threads: u32,
) -> Result<u32, GpuError> {
    finish_kernel(scratch.channels, scratch.temporal(), cube_threads)?;
    check_stats(scratch, views)?;
    check_readings(views.readings, slot)?;

    let derive = dispatch_block_derive(client, scratch, views)?;
    let immerkaer = scratch.immerkaer.queue(client)?;
    let accept = dispatch_block_accept(client, scratch, views)?;
    let sample = match scratch.sample.as_ref() {
        Some(sample) => sample.batch.queue(client)?,
        None => 0,
    };
    let finish = queue_sample_finish(client, scratch, views.readings, slot, cube_threads)?;

    Ok(derive + immerkaer + accept + sample + finish)
}

/// Queues the Immerkær cube lanes, with temporal stats every block's derived values, and the clear
/// of every batch, returning how many launches that took.
#[cfg(any(test, feature = "bench-api"))]
pub fn queue_block_derive(
    client: &GpuClient,
    scratch: &ReadingScratch,
    views: ReadingViews<'_>,
) -> Result<u32, GpuError> {
    check_stats(scratch, views)?;

    dispatch_block_derive(client, scratch, views)
}

/// [queue_block_derive] on views [check_stats] has passed.
fn dispatch_block_derive(
    client: &GpuClient,
    scratch: &ReadingScratch,
    views: ReadingViews<'_>,
) -> Result<u32, GpuError> {
    let geometry = scratch.geometry;
    let cubes = frame_cube_count(geometry.width, geometry.height);
    let blocks = if scratch.temporal() { scratch.blocks() } else { 0 };
    let threads = cubes.max(blocks);
    let workgroups = threads.div_ceil(NOISE_BLOCK_1D);

    let spec = [
        geometry.width,
        geometry.height,
        scratch.channels,
        u32::from(scratch.temporal()),
        SQRT_2.to_bits(),
    ];
    let scale = immerkaer_sigma_scale();
    let push = [scale.to_bits()];

    let bindings = derive_bindings(client, scratch, views);
    let launch = Launch {
        kernel: &NOISE_BLOCK_DERIVE,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [workgroups, 1, 1],
    };
    client.dispatch(&launch)?;

    Ok(1)
}

fn derive_bindings<'a>(
    client: &'a GpuClient,
    scratch: &'a ReadingScratch,
    views: ReadingViews<'a>,
) -> [BufferRange<'a>; 10] {
    let immerkaer = &scratch.immerkaer;
    let dummy = client.dummy_buffer().whole();
    if let (Some(sample), Some(records)) = (scratch.sample.as_ref(), views.records) {
        return [
            views.partials,
            records,
            sample.block_values.whole(),
            sample.block_flags.whole(),
            immerkaer.keys().whole(),
            immerkaer.tags().whole(),
            immerkaer.histogram().whole(),
            immerkaer.state().whole(),
            sample.batch.histogram().whole(),
            sample.batch.state().whole(),
        ];
    }

    [
        views.partials,
        dummy,
        dummy,
        dummy,
        immerkaer.keys().whole(),
        immerkaer.tags().whole(),
        immerkaer.histogram().whole(),
        immerkaer.state().whole(),
        dummy,
        dummy,
    ]
}

/// Queues the outlier ceiling and the sample batch's lanes, returning how many launches that took.
///
/// Without temporal stats it queues nothing.
#[cfg(any(test, feature = "bench-api"))]
pub fn queue_block_accept(
    client: &GpuClient,
    scratch: &ReadingScratch,
    views: ReadingViews<'_>,
) -> Result<u32, GpuError> {
    check_stats(scratch, views)?;

    dispatch_block_accept(client, scratch, views)
}

/// [queue_block_accept] on views [check_stats] has passed.
fn dispatch_block_accept(
    client: &GpuClient,
    scratch: &ReadingScratch,
    views: ReadingViews<'_>,
) -> Result<u32, GpuError> {
    let (Some(sample), Some(records)) = (scratch.sample.as_ref(), views.records) else {
        return Ok(0);
    };

    let geometry = scratch.geometry;
    let workgroups = scratch.blocks().div_ceil(SELECT_CUBE_THREADS);
    let immerkaer = &scratch.immerkaer;

    let spec = [geometry.width, geometry.height];
    let bindings = [
        records,
        sample.block_values.whole(),
        sample.block_flags.whole(),
        immerkaer.histogram().whole(),
        immerkaer.state().whole(),
        sample.batch.keys().whole(),
        sample.batch.tags().whole(),
    ];
    let launch = Launch {
        kernel: accept_kernel(scratch.channels),
        spec: &spec,
        push: &[],
        bindings: &bindings,
        groups: [workgroups, 1, 1],
    };
    client.dispatch(&launch)?;

    Ok(1)
}

/// Queues the finish, which writes reading `slot` of `readings` on `cube_threads` threads, returning
/// how many launches that took.
pub fn queue_sample_finish(
    client: &GpuClient,
    scratch: &ReadingScratch,
    readings: BufferRange<'_>,
    slot: u32,
    cube_threads: u32,
) -> Result<u32, GpuError> {
    let kernel = finish_kernel(scratch.channels, scratch.temporal(), cube_threads)?;
    check_readings(readings, slot)?;

    let blocks = scratch.blocks() as f32;
    let push = [slot, blocks.to_bits(), scratch.min_accepted];

    // A finish without temporal stats binds only the first three buffers.
    let dummy = client.dummy_buffer().whole();
    let (sample_histogram, sample_state) = match scratch.sample.as_ref() {
        Some(sample) => (sample.batch.histogram().whole(), sample.batch.state().whole()),
        None => (dummy, dummy),
    };
    let immerkaer = &scratch.immerkaer;
    let bindings = [
        immerkaer.histogram().whole(),
        immerkaer.state().whole(),
        readings,
        sample_histogram,
        sample_state,
    ];
    let bound = &bindings[..kernel.binding_slots() as usize];

    let launch = Launch {
        kernel,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: bound,
        groups: [1, 1, 1],
    };
    client.dispatch(&launch)?;

    Ok(1)
}

/// Fails unless `views` holds records exactly when `scratch` has a sample, and every stats view
/// covers one slot.
fn check_stats(scratch: &ReadingScratch, views: ReadingViews<'_>) -> Result<(), GpuError> {
    let name = NOISE_BLOCK_DERIVE.name;
    let geometry = scratch.geometry;
    let has_records = views.records.is_some();

    if has_records != scratch.temporal() {
        return Err(GpuError::LaunchMismatch {
            name,
            what: "records views",
            expected: usize::from(scratch.temporal()),
            got: usize::from(has_records),
        });
    }

    let partials_bytes = partials_words(geometry) as u64 * WORD_BYTES;
    check_bytes(name, "partials bytes", partials_bytes, views.partials)?;

    if let Some(records) = views.records {
        let records_bytes = records_words(geometry, scratch.channels) as u64 * WORD_BYTES;
        check_bytes(name, "records bytes", records_bytes, records)?;
    }

    Ok(())
}

/// The `f32` words of one slot's Immerkær partials.
pub fn partials_words(geometry: FrameGeometry) -> usize {
    partials_len(geometry.width, geometry.height)
}

/// The `f32` words of one slot's temporal stats records.
pub fn records_words(geometry: FrameGeometry, channels: u32) -> usize {
    temporal_stats_slot_len(geometry.width, geometry.height, channels)
}

/// Fails unless `readings` holds reading `slot`.
fn check_readings(readings: BufferRange<'_>, slot: u32) -> Result<(), GpuError> {
    let readings_words = (u64::from(slot) + 1) * u64::from(READING_WORDS);
    let readings_bytes = readings_words * WORD_BYTES;

    check_bytes(FINISH_NAME, "readings bytes", readings_bytes, readings)
}
