use bytemuck::{Pod, Zeroable};

use super::constants::{
    Centre,
    MEMBER_WORDS,
    SLIDING_BOX_EXACT_REFS_X,
    SLIDING_BOX_EXACT_REFS_Y,
    SLIDING_BOX_REFS_SIDE,
    SLIDING_BOX_WIDE_REFS_X,
    SLIDING_BOX_WIDE_REFS_Y,
    SLIDING_BOX_WIDE_W64_REFS_X,
    Walk,
};
use super::entries::{CollabEntryKey, CollabKind, RadiusBucket, SearchType, collab_kernel_entry};
use super::geometry::{fused_cubes_x, ref_count, refs_along};
use super::{PATCH_SIZE, SEARCH_GROUPS};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES, check_channels};
use crate::noise::{GRAIN_AUTOCOV_WORDS, check_bytes};
use crate::tune::sites::SearchVariant;

/// Bytes per f16 element in the half-precision search ring.
const HALF_BYTES: u64 = size_of::<half::f16>() as u64;

/// Push constants for every `collab_search` entry.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SearchPush {
    /// Ring slot holding the centre frame.
    centre_slot: u32,
    /// Minimum motion-block confidence for temporal members.
    c_min: f32,
}

/// Geometry, parameters and buffers for one `collab_search` launch.
pub struct CollabSearchLaunch<'a> {
    /// Interleaved f32 frame ring, `width * height * channels` words per slot.
    pub ring: &'a GpuBuffer,
    /// Optional f16 copy of `ring` for half-precision search, or `None` for f32 search.
    pub search_ring: Option<&'a GpuBuffer>,
    /// Motion vectors, `mv_stride` words per neighbour.
    pub mv_field: &'a GpuBuffer,
    /// Block confidences, `conf_stride` words per neighbour.
    pub confidence: &'a GpuBuffer,
    /// Ring slot index of each temporal neighbour, `2 * radius` words.
    pub neighbour_slots: &'a GpuBuffer,
    /// Luma grain autocovariance table, or `None` when grain matching is off.
    pub grain_autocov: Option<&'a GpuBuffer>,
    /// Output member buffer, `ref_count(width, height) * MEMBER_WORDS` words.
    pub members: &'a GpuBuffer,
    /// Ring slot holding the centre frame.
    pub centre_slot: u32,
    /// Minimum motion-block confidence for temporal members.
    pub c_min: f32,
    /// Temporal radius in frames.
    pub radius: u32,
    /// Frames per temporal volume, 2 or 4.
    pub grid_frames: u32,
    /// Words between consecutive neighbours in `mv_field`.
    pub mv_stride: u32,
    /// Words between consecutive neighbours in `confidence`.
    pub conf_stride: u32,
    /// Motion block step in pixels.
    pub blk_step: u32,
    /// Motion block side in pixels.
    pub blksize: u32,
    /// Motion blocks across the frame.
    pub blocks_x: u32,
    /// Motion blocks down the frame.
    pub blocks_y: u32,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Channels per pixel, 1 for luma and 2 for chroma.
    pub channels: u32,
    /// Centre search half-width in pixels, between 1 and 16.
    pub spatial_radius: u32,
}

fn search_entry_key(
    channels: u32,
    bucket: RadiusBucket,
    search: SearchType,
    centre: Centre,
) -> CollabEntryKey {
    match centre {
        Centre::StripShared => CollabEntryKey {
            kind: CollabKind::SearchStrip,
            groups: SEARCH_GROUPS,
            channels,
            search,
            tiled: false,
            bucket: None,
        },
        Centre::SlidingBox => CollabEntryKey {
            kind: CollabKind::SearchBox,
            groups: SEARCH_GROUPS,
            channels,
            search,
            tiled: false,
            bucket: None,
        },
        Centre::SlidingBoxWide => CollabEntryKey {
            kind: CollabKind::SearchBoxWide,
            groups: SEARCH_GROUPS,
            channels,
            search,
            tiled: false,
            bucket: Some(bucket),
        },
        Centre::SlidingBoxWideW32 => CollabEntryKey {
            kind: CollabKind::SearchBoxWideW32,
            groups: SEARCH_GROUPS,
            channels,
            search,
            tiled: false,
            bucket: Some(bucket),
        },
        Centre::SlidingBoxWideW64 => CollabEntryKey {
            kind: CollabKind::SearchBoxWideW64,
            groups: SEARCH_GROUPS,
            channels,
            search,
            tiled: false,
            bucket: Some(bucket),
        },
        Centre::SlidingBoxExact => CollabEntryKey {
            kind: CollabKind::SearchBoxExact,
            groups: SEARCH_GROUPS,
            channels,
            search,
            tiled: false,
            bucket: Some(bucket),
        },
        Centre::Global | Centre::Tiled | Centre::Sliding => {
            let tiled = centre == Centre::Tiled;
            let entry_bucket = if tiled | (channels == 1) {
                Some(bucket)
            } else {
                None
            };

            CollabEntryKey {
                kind: CollabKind::Search,
                groups: SEARCH_GROUPS,
                channels,
                search,
                tiled,
                bucket: entry_bucket,
            }
        },
    }
}

/// Picks the `collab_search` shader entry for `channels`, `spatial_radius`, `search` and `variant`.
pub(crate) fn search_kernel(
    channels: u32,
    spatial_radius: u32,
    search: SearchType,
    variant: SearchVariant,
) -> Result<&'static KernelEntry, GpuError> {
    let bucket = RadiusBucket::for_radius(spatial_radius)?;
    let key = search_entry_key(channels, bucket, search, variant.0.centre);
    collab_kernel_entry(key)
}

/// Maps `walk` to its shader spec constant encoding.
fn walk_code(walk: Walk) -> u32 {
    match walk {
        Walk::Clipped => 0,
        Walk::Uniform => 1,
    }
}

/// Maps `centre` to its shader spec constant encoding.
fn centre_code(centre: Centre) -> u32 {
    match centre {
        Centre::Global => 0,
        Centre::Tiled => 1,
        Centre::Sliding => 2,
        Centre::StripShared => 3,
        Centre::SlidingBox => 4,
        Centre::SlidingBoxWide => 5,
        Centre::SlidingBoxWideW32 => 6,
        Centre::SlidingBoxWideW64 => 7,
        Centre::SlidingBoxExact => 8,
    }
}

/// Maximum specialisation constants any collaborative kernel declares.
const MAX_SPECS: usize = 24;

/// Selects the spec values that survived dead-code stripping in `kernel` into a stack buffer.
fn spec_values_stack(kernel: &KernelEntry, values: &[u32]) -> Result<([u32; MAX_SPECS], usize), GpuError> {
    let count = kernel.spec_ids.len();
    if count > MAX_SPECS {
        return Err(GpuError::LaunchMismatch {
            name: kernel.name,
            what: "specialisation constants or fewer",
            expected: MAX_SPECS,
            got: count,
        });
    }

    let mut selected = [0u32; MAX_SPECS];
    for (slot, &id) in selected[..count].iter_mut().zip(kernel.spec_ids) {
        *slot = values[id as usize];
    }

    Ok((selected, count))
}

/// Selects the spec values that survived dead-code stripping in `kernel`.
fn spec_values(kernel: &KernelEntry, values: &[u32]) -> Vec<u32> {
    kernel.spec_ids.iter().map(|id| values[*id as usize]).collect()
}

/// Builds the surviving specialisation constants for a `collab_search` dispatch.
pub(crate) fn search_spec(
    kernel: &KernelEntry,
    shape: &crate::tune::sites::CollabShape,
    variant: SearchVariant,
) -> Vec<u32> {
    let all_spec = [
        shape.radius,
        shape.grid_frames,
        shape.mv_stride,
        shape.conf_stride,
        shape.blk_step,
        shape.blksize,
        shape.blocks_x,
        shape.blocks_y,
        shape.width,
        shape.height,
        shape.refs_x,
        shape.spatial_radius,
        walk_code(variant.0.walk),
        centre_code(variant.0.centre),
        u32::from(variant.0.batched),
        u32::from(shape.grain_matching),
        shape.refs_y,
    ];

    spec_values(kernel, &all_spec)
}

/// Checks geometry preconditions before checking buffer lengths.
fn check_geometry(kernel: &KernelEntry, launch: &CollabSearchLaunch) -> Result<(), GpuError> {
    check_channels(kernel, launch.channels)?;

    if (launch.width < PATCH_SIZE) | (launch.height < PATCH_SIZE) {
        return Err(GpuError::LaunchMismatch {
            name: kernel.name,
            what: "frame dimensions",
            expected: PATCH_SIZE as usize,
            got: launch.width.min(launch.height) as usize,
        });
    }

    if (launch.grid_frames != 2) & (launch.grid_frames != 4) {
        return Err(GpuError::LaunchMismatch {
            name: kernel.name,
            what: "grid frames",
            expected: 2,
            got: launch.grid_frames as usize,
        });
    }

    if launch.radius == 0 {
        return Err(GpuError::LaunchMismatch {
            name: kernel.name,
            what: "temporal radius",
            expected: 1,
            got: 0,
        });
    }

    if (launch.channels != 1) & launch.grain_autocov.is_some() {
        return Err(GpuError::MissingVariant {
            name: kernel.name,
            variant: "grain matching on chroma".to_string(),
        });
    }

    Ok(())
}

/// Queues `collab_search` for `variant`, writing each reference's members and group word.
pub(crate) fn run_collab_search(
    client: &GpuClient,
    launch: &CollabSearchLaunch,
    variant: SearchVariant,
) -> Result<(), GpuError> {
    let search_type = if launch.search_ring.is_some() {
        SearchType::F16
    } else {
        SearchType::F32
    };
    let kernel = search_kernel(launch.channels, launch.spatial_radius, search_type, variant)?;
    check_geometry(kernel, launch)?;

    let pixels = u64::from(launch.width) * u64::from(launch.height);
    let frame_bytes = pixels * u64::from(launch.channels) * WORD_BYTES;
    let ring_min_bytes = u64::from(launch.centre_slot + 1) * frame_bytes;
    let neighbours = u64::from(launch.radius) * 2;
    let mv_bytes = neighbours * u64::from(launch.mv_stride) * WORD_BYTES;
    let conf_bytes = neighbours * u64::from(launch.conf_stride) * WORD_BYTES;
    let slots_bytes = neighbours * WORD_BYTES;
    let refs = ref_count(launch.width, launch.height) as u64;
    let members_bytes = refs * u64::from(MEMBER_WORDS) * WORD_BYTES;

    let ring_range = launch.ring.whole();
    let mv_range = launch.mv_field.whole();
    let conf_range = launch.confidence.whole();
    let slots_range = launch.neighbour_slots.whole();
    let members_range = launch.members.whole();

    check_bytes(kernel.name, "ring bytes", ring_min_bytes, ring_range)?;
    check_bytes(kernel.name, "mv_field bytes", mv_bytes, mv_range)?;
    check_bytes(kernel.name, "confidence bytes", conf_bytes, conf_range)?;
    check_bytes(kernel.name, "neighbour_slots bytes", slots_bytes, slots_range)?;
    check_bytes(kernel.name, "members bytes", members_bytes, members_range)?;

    let search_range = match launch.search_ring {
        Some(buffer) => {
            let half_frame_bytes = pixels * u64::from(launch.channels) * HALF_BYTES;
            let search_min_bytes = u64::from(launch.centre_slot + 1) * half_frame_bytes;
            let range = buffer.whole();
            check_bytes(kernel.name, "search_ring bytes", search_min_bytes, range)?;
            Some(range)
        },
        None => None,
    };

    let grain_range = match launch.grain_autocov {
        Some(buffer) => {
            let grain_bytes = u64::from(GRAIN_AUTOCOV_WORDS) * WORD_BYTES;
            let range = buffer.whole();
            check_bytes(kernel.name, "grain_autocov bytes", grain_bytes, range)?;
            buffer.range(0, grain_bytes)
        },
        None => client.dummy_buffer().whole(),
    };

    let refs_x = refs_along(launch.width);
    let refs_y = refs_along(launch.height);
    let groups = match variant.0.centre {
        Centre::SlidingBox => {
            let cubes_x = refs_x.div_ceil(SLIDING_BOX_REFS_SIDE);
            let cubes_y = refs_y.div_ceil(SLIDING_BOX_REFS_SIDE);
            [cubes_x, cubes_y, 1]
        },
        Centre::SlidingBoxWide | Centre::SlidingBoxWideW32 => {
            let cubes_x = refs_x.div_ceil(SLIDING_BOX_WIDE_REFS_X);
            let cubes_y = refs_y.div_ceil(SLIDING_BOX_WIDE_REFS_Y);
            [cubes_x, cubes_y, 1]
        },
        Centre::SlidingBoxWideW64 => {
            let cubes_x = refs_x.div_ceil(SLIDING_BOX_WIDE_W64_REFS_X);
            let cubes_y = refs_y.div_ceil(SLIDING_BOX_WIDE_REFS_Y);
            [cubes_x, cubes_y, 1]
        },
        Centre::SlidingBoxExact => {
            let cubes_x = refs_x.div_ceil(SLIDING_BOX_EXACT_REFS_X);
            let cubes_y = refs_y.div_ceil(SLIDING_BOX_EXACT_REFS_Y);
            [cubes_x, cubes_y, 1]
        },
        Centre::Global | Centre::Tiled | Centre::Sliding | Centre::StripShared => {
            let cubes_x = fused_cubes_x(launch.width, SEARCH_GROUPS);
            [cubes_x, refs_y, 1]
        },
    };

    let all_spec = [
        launch.radius,
        launch.grid_frames,
        launch.mv_stride,
        launch.conf_stride,
        launch.blk_step,
        launch.blksize,
        launch.blocks_x,
        launch.blocks_y,
        launch.width,
        launch.height,
        refs_x,
        launch.spatial_radius,
        walk_code(variant.0.walk),
        centre_code(variant.0.centre),
        u32::from(variant.0.batched),
        u32::from(launch.grain_autocov.is_some()),
        refs_y,
    ];
    let (spec_buf, spec_len) = spec_values_stack(kernel, &all_spec)?;
    let spec = &spec_buf[..spec_len];

    let push = SearchPush {
        centre_slot: launch.centre_slot,
        c_min: launch.c_min,
    };
    let push_bytes = bytemuck::bytes_of(&push);

    let mv_bound = launch.mv_field.range(0, mv_bytes);
    let conf_bound = launch.confidence.range(0, conf_bytes);
    let slots_bound = launch.neighbour_slots.range(0, slots_bytes);
    let members_bound = launch.members.range(0, members_bytes);

    match search_range {
        Some(search_bound) => {
            let bindings = [
                ring_range,
                search_bound,
                mv_bound,
                conf_bound,
                slots_bound,
                grain_range,
                members_bound,
            ];
            let dispatch = Launch {
                kernel,
                spec,
                push: push_bytes,
                bindings: &bindings,
                groups,
            };
            client.dispatch(&dispatch)
        },
        None => {
            let bindings = [
                ring_range,
                mv_bound,
                conf_bound,
                slots_bound,
                grain_range,
                members_bound,
            ];
            let dispatch = Launch {
                kernel,
                spec,
                push: push_bytes,
                bindings: &bindings,
                groups,
            };
            client.dispatch(&dispatch)
        },
    }
}
