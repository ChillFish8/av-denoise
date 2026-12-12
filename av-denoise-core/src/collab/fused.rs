use bytemuck::{Pod, Zeroable};

use super::PATCH_SIZE;
use super::constants::{Centre, CollabVariant, Walk};
use super::entries::{CollabEntryKey, CollabKind, RadiusBucket, SearchType, collab_entry_name};
use super::geometry::{fused_cubes_x, ref_count, refs_along};
use crate::gpu::{
    GpuBuffer,
    GpuClient,
    GpuError,
    KernelEntry,
    Launch,
    WORD_BYTES,
    check_channels,
    shader_index,
};
use crate::noise::colour_fit::colour_table_spec;
use crate::noise::{DERIVED_WORDS, GRAIN_AUTOCOV_WORDS, check_bytes};

/// Bytes per f16 element in the half-precision search ring.
const HALF_BYTES: u64 = size_of::<half::f16>() as u64;

/// Push constants for every `collab_fused` entry.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FusedPush {
    /// Ring slot holding the centre frame.
    centre_slot: u32,
    /// Minimum motion-block confidence for temporal members.
    c_min: f32,
    /// Hard threshold in standard deviations.
    lambda_ht: f32,
    /// Fixed-point scale of `accum`.
    accum_scale: f32,
    /// Factor from a normalised sample to the 8-bit colour table scale.
    colour_scale: f32,
    /// Non-zero when chroma colour gains apply.
    colour_on: u32,
    /// Pooled threshold scale relative to `lambda_ht`.
    pool_ratio: f32,
}

/// Geometry, parameters and buffers for one `collab_fused` launch.
pub struct CollabFusedLaunch<'a> {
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
    /// Derived noise buffer.
    pub noise: &'a GpuBuffer,
    /// One log gain table per chroma channel, when chroma colour gains are bound.
    pub colour_gains: Option<&'a GpuBuffer>,
    /// Centre frame's block means, when chroma colour gains are bound.
    pub colour_means: Option<&'a GpuBuffer>,
    /// Luma noise level of each 8x8 cell, when luma reads a cell map.
    pub noise_map: Option<&'a GpuBuffer>,
    /// Eight DCT noise profile values.
    pub dct_profile: &'a GpuBuffer,
    /// [PATCH_SIZE] aggregation window taps.
    pub kaiser: &'a GpuBuffer,
    /// Luma grain autocovariance table, or `None` when grain matching is off.
    pub grain_autocov: Option<&'a GpuBuffer>,
    /// Every region's fixed-point weighted values, `channels` words per pixel.
    pub accum: &'a GpuBuffer,
    /// Every region's patch-weight map, one word per pixel.
    pub wsum: &'a GpuBuffer,
    /// One inverse-variance group weight per reference patch.
    pub group_weight: &'a GpuBuffer,
    /// Ring slot holding the centre frame.
    pub centre_slot: u32,
    /// Minimum motion-block confidence for temporal members.
    pub c_min: f32,
    /// Hard threshold in standard deviations.
    pub lambda_ht: f32,
    /// Fixed-point scale of `accum`.
    pub accum_scale: f32,
    /// Factor from a normalised sample to the 8-bit colour table scale.
    pub colour_scale: f32,
    /// Whether chroma thresholds scale by the colour gains.
    pub colour_on: bool,
    /// Pooled threshold scale relative to `lambda_ht`.
    pub pool_ratio: f32,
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
    /// Whether the filter runs the pooled threshold.
    pub pooled: bool,
}

/// Resolves `name` to its generated shader entry, or returns a missing-variant error.
fn find_kernel(name: &'static str) -> Result<&'static KernelEntry, GpuError> {
    let found = shader_index::ALL.iter().copied().find(|entry| entry.name == name);

    found.ok_or_else(|| GpuError::MissingVariant {
        name: "collab_fused",
        variant: name.to_string(),
    })
}

/// Picks the `collab_fused` shader entry for `channels`, `spatial_radius`, `search` and `variant`.
pub(crate) fn fused_kernel(
    channels: u32,
    spatial_radius: u32,
    search: SearchType,
    variant: CollabVariant,
) -> Result<&'static KernelEntry, GpuError> {
    if matches!(variant.centre, Centre::StripShared | Centre::SlidingBox) {
        let name = variant.centre.name_suffix().trim_start_matches('_').to_string();
        return Err(GpuError::MissingVariant {
            name: "collab_fused",
            variant: name,
        });
    }

    let bucket = RadiusBucket::for_radius(spatial_radius)?;
    let tiled = variant.centre == Centre::Tiled;
    let entry_bucket = if tiled | (channels == 1) {
        Some(bucket)
    } else {
        None
    };

    let key = CollabEntryKey {
        kind: CollabKind::Fused,
        groups: variant.groups,
        channels,
        search,
        tiled,
        bucket: entry_bucket,
    };
    let name = collab_entry_name(key)?;

    find_kernel(name)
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
        Centre::StripShared | Centre::SlidingBox => unreachable!("search-only centre variant"),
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

/// Builds the surviving specialisation constants for a `collab_fused` dispatch.
pub(crate) fn fused_spec(
    kernel: &KernelEntry,
    shape: &crate::tune::sites::CollabShape,
    variant: CollabVariant,
) -> Vec<u32> {
    let colour_spec = colour_table_spec();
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
        walk_code(variant.walk),
        centre_code(variant.centre),
        u32::from(variant.batched),
        u32::from(shape.grain_matching),
        u32::from(shape.pooled),
        colour_spec[0],
        colour_spec[1],
        colour_spec[2],
        colour_spec[3],
        colour_spec[4],
        colour_spec[5],
    ];

    spec_values(kernel, &all_spec)
}

/// Checks geometry preconditions before checking buffer lengths.
fn check_geometry(kernel: &KernelEntry, launch: &CollabFusedLaunch) -> Result<(), GpuError> {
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

impl GpuClient {
    /// Queues `collab_fused` for `variant`, searching, filtering and scattering every group in one
    /// dispatch.
    pub fn run_collab_fused(
        &self,
        launch: &CollabFusedLaunch,
        variant: CollabVariant,
    ) -> Result<(), GpuError> {
        let search_type = if launch.search_ring.is_some() {
            SearchType::F16
        } else {
            SearchType::F32
        };
        let kernel = fused_kernel(launch.channels, launch.spatial_radius, search_type, variant)?;
        check_geometry(kernel, launch)?;

        let pixels = u64::from(launch.width) * u64::from(launch.height);
        let min_slots = u64::from(launch.centre_slot) + 1;
        let channels = u64::from(launch.channels);
        let frame_bytes = pixels * channels * WORD_BYTES;
        let min_ring_bytes = min_slots * frame_bytes;
        let min_wsum_bytes = min_slots * pixels * WORD_BYTES;
        let neighbours = u64::from(launch.radius) * 2;
        let mv_bytes = neighbours * u64::from(launch.mv_stride) * WORD_BYTES;
        let conf_bytes = neighbours * u64::from(launch.conf_stride) * WORD_BYTES;
        let slots_bytes = neighbours * WORD_BYTES;
        let noise_bytes = u64::from(DERIVED_WORDS) * WORD_BYTES;
        let profile_bytes = 8 * WORD_BYTES;
        let kaiser_bytes = u64::from(PATCH_SIZE) * WORD_BYTES;
        let refs = ref_count(launch.width, launch.height) as u64;
        let weight_bytes = refs * WORD_BYTES;

        let ring_range = launch.ring.whole();
        let mv_range = launch.mv_field.whole();
        let conf_range = launch.confidence.whole();
        let slots_range = launch.neighbour_slots.whole();
        let noise_range = launch.noise.whole();
        let profile_range = launch.dct_profile.whole();
        let kaiser_range = launch.kaiser.whole();
        let accum_range = launch.accum.whole();
        let wsum_range = launch.wsum.whole();
        let weight_range = launch.group_weight.whole();

        check_bytes(kernel.name, "ring bytes", min_ring_bytes, ring_range)?;
        check_bytes(kernel.name, "mv_field bytes", mv_bytes, mv_range)?;
        check_bytes(kernel.name, "confidence bytes", conf_bytes, conf_range)?;
        check_bytes(kernel.name, "neighbour_slots bytes", slots_bytes, slots_range)?;
        check_bytes(kernel.name, "noise bytes", noise_bytes, noise_range)?;
        check_bytes(kernel.name, "dct_profile bytes", profile_bytes, profile_range)?;
        check_bytes(kernel.name, "kaiser bytes", kaiser_bytes, kaiser_range)?;
        check_bytes(kernel.name, "accum bytes", min_ring_bytes, accum_range)?;
        check_bytes(kernel.name, "wsum bytes", min_wsum_bytes, wsum_range)?;
        check_bytes(kernel.name, "group_weight bytes", weight_bytes, weight_range)?;

        let search_range = match launch.search_ring {
            Some(buffer) => {
                let half_frame_bytes = pixels * channels * HALF_BYTES;
                let search_min_bytes = min_slots * half_frame_bytes;
                let range = buffer.whole();
                check_bytes(kernel.name, "search_ring bytes", search_min_bytes, range)?;
                Some(range)
            },
            None => None,
        };

        let dummy = self.dummy_buffer();
        let colour_gains_range = match launch.colour_gains {
            Some(buffer) => buffer.whole(),
            None => dummy.whole(),
        };
        let colour_means_range = match launch.colour_means {
            Some(buffer) => buffer.whole(),
            None => dummy.whole(),
        };
        let noise_map_range = match launch.noise_map {
            Some(buffer) => buffer.whole(),
            None => dummy.whole(),
        };
        let grain_range = match launch.grain_autocov {
            Some(buffer) => {
                let grain_bytes = u64::from(GRAIN_AUTOCOV_WORDS) * WORD_BYTES;
                let range = buffer.whole();
                check_bytes(kernel.name, "grain_autocov bytes", grain_bytes, range)?;
                buffer.range(0, grain_bytes)
            },
            None => dummy.whole(),
        };

        let refs_x = refs_along(launch.width);
        let refs_y = refs_along(launch.height);
        let cubes_x = fused_cubes_x(launch.width, variant.groups);
        let colour_spec = colour_table_spec();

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
            walk_code(variant.walk),
            centre_code(variant.centre),
            u32::from(variant.batched),
            u32::from(launch.grain_autocov.is_some()),
            u32::from(launch.pooled),
            colour_spec[0],
            colour_spec[1],
            colour_spec[2],
            colour_spec[3],
            colour_spec[4],
            colour_spec[5],
        ];
        let (spec_buf, spec_len) = spec_values_stack(kernel, &all_spec)?;
        let spec = &spec_buf[..spec_len];

        let push = FusedPush {
            centre_slot: launch.centre_slot,
            c_min: launch.c_min,
            lambda_ht: launch.lambda_ht,
            accum_scale: launch.accum_scale,
            colour_scale: launch.colour_scale,
            colour_on: u32::from(launch.colour_on),
            pool_ratio: launch.pool_ratio,
        };
        let push_bytes = bytemuck::bytes_of(&push);

        let mv_bound = launch.mv_field.range(0, mv_bytes);
        let conf_bound = launch.confidence.range(0, conf_bytes);
        let slots_bound = launch.neighbour_slots.range(0, slots_bytes);
        let noise_bound = launch.noise.range(0, noise_bytes);
        let profile_bound = launch.dct_profile.range(0, profile_bytes);
        let kaiser_bound = launch.kaiser.range(0, kaiser_bytes);
        let weight_bound = launch.group_weight.range(0, weight_bytes);

        match search_range {
            Some(search_bound) => {
                let bindings = [
                    ring_range,
                    search_bound,
                    mv_bound,
                    conf_bound,
                    slots_bound,
                    noise_bound,
                    colour_gains_range,
                    colour_means_range,
                    noise_map_range,
                    profile_bound,
                    kaiser_bound,
                    grain_range,
                    accum_range,
                    wsum_range,
                    weight_bound,
                ];
                let dispatch = Launch {
                    kernel,
                    spec,
                    push: push_bytes,
                    bindings: &bindings,
                    groups: [cubes_x, refs_y, 1],
                };
                self.dispatch(&dispatch)
            },
            None => {
                let bindings = [
                    ring_range,
                    mv_bound,
                    conf_bound,
                    slots_bound,
                    noise_bound,
                    colour_gains_range,
                    colour_means_range,
                    noise_map_range,
                    profile_bound,
                    kaiser_bound,
                    grain_range,
                    accum_range,
                    wsum_range,
                    weight_bound,
                ];
                let dispatch = Launch {
                    kernel,
                    spec,
                    push: push_bytes,
                    bindings: &bindings,
                    groups: [cubes_x, refs_y, 1],
                };
                self.dispatch(&dispatch)
            },
        }
    }
}
