use bytemuck::{Pod, Zeroable};

use super::PATCH_SIZE;
use super::constants::{FilterTranspose, MEMBER_WORDS};
use super::geometry::{fused_cubes_x, ref_count, refs_along};
use crate::gpu::shader_index::{
    COLLAB_FILTER_G4_C1,
    COLLAB_FILTER_G4_C2,
    COLLAB_FILTER_G8_C1,
    COLLAB_FILTER_G8_C2,
    COLLAB_FILTER_G16_C1,
    COLLAB_FILTER_G16_C2,
    COLLAB_FILTER_LDS_G4_C1,
    COLLAB_FILTER_LDS_G4_C2,
    COLLAB_FILTER_LDS_G8_C1,
    COLLAB_FILTER_LDS_G8_C2,
    COLLAB_FILTER_LDS_G16_C1,
    COLLAB_FILTER_LDS_G16_C2,
};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES, check_channels};
use crate::noise::colour_fit::colour_table_spec;
use crate::noise::{DERIVED_WORDS, check_bytes};

/// Push constants for the split collab filter entries.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FilterPush {
    centre_slot: u32,
    lambda_ht: f32,
    accum_scale: f32,
    pool_ratio: f32,
    colour_scale: f32,
    colour_on: u32,
}

/// Everything [GpuClient::run_collab_filter] needs to launch one filter pass.
pub struct CollabFilterLaunch<'a> {
    /// The frame ring, in ring-slot order, `channels` words per pixel.
    pub ring: &'a GpuBuffer,
    /// The member buffer written by the search, [MEMBER_WORDS] words per reference.
    pub members: &'a GpuBuffer,
    /// The ring slot of each packed neighbour index.
    pub neighbour_slots: &'a GpuBuffer,
    /// The derived noise buffer.
    pub noise: &'a GpuBuffer,
    /// One log gain table per chroma channel, when chroma colour gains are bound.
    pub colour_gains: Option<&'a GpuBuffer>,
    /// The centre frame's block means, when chroma colour gains are bound.
    pub colour_means: Option<&'a GpuBuffer>,
    /// The luma noise level of each 8x8 cell, when luma reads a cell map.
    pub noise_map: Option<&'a GpuBuffer>,
    /// Eight DCT noise profile values.
    pub dct_profile: &'a GpuBuffer,
    /// [PATCH_SIZE] aggregation window taps.
    pub kaiser: &'a GpuBuffer,
    /// Every region's fixed-point weighted values, `channels` words per pixel.
    pub accum: &'a GpuBuffer,
    /// Every region's patch-weight map, one word per pixel.
    pub wsum: &'a GpuBuffer,
    /// One inverse-variance group weight per reference patch.
    pub group_weight: &'a GpuBuffer,
    /// The ring slot the pass is centred on.
    pub centre_slot: u32,
    /// The hard threshold in standard deviations.
    pub lambda_ht: f32,
    /// The fixed-point scale of `accum`.
    pub accum_scale: f32,
    /// The pooled threshold scale relative to `lambda_ht`.
    pub pool_ratio: f32,
    /// The factor from a normalised sample to the 8-bit colour table scale.
    pub colour_scale: f32,
    /// Whether chroma thresholds scale by the colour gains.
    pub colour_on: bool,
    /// The frames per volume in a grid group, 2 or 4.
    pub grid_frames: u32,
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
    /// The channels of one pixel, 1 for luma and 2 for chroma.
    pub channels: u32,
    /// Whether the filter runs the pooled threshold.
    pub pooled: bool,
}

pub(crate) fn filter_kernel(
    groups: u32,
    channels: u32,
    transpose: FilterTranspose,
) -> Result<&'static KernelEntry, GpuError> {
    match (transpose, groups, channels) {
        (FilterTranspose::Shuffle, 4, 1) => Ok(&COLLAB_FILTER_G4_C1),
        (FilterTranspose::Shuffle, 4, 2) => Ok(&COLLAB_FILTER_G4_C2),
        (FilterTranspose::Shuffle, 8, 1) => Ok(&COLLAB_FILTER_G8_C1),
        (FilterTranspose::Shuffle, 8, 2) => Ok(&COLLAB_FILTER_G8_C2),
        (FilterTranspose::Shuffle, 16, 1) => Ok(&COLLAB_FILTER_G16_C1),
        (FilterTranspose::Shuffle, 16, 2) => Ok(&COLLAB_FILTER_G16_C2),
        (FilterTranspose::Lds, 4, 1) => Ok(&COLLAB_FILTER_LDS_G4_C1),
        (FilterTranspose::Lds, 4, 2) => Ok(&COLLAB_FILTER_LDS_G4_C2),
        (FilterTranspose::Lds, 8, 1) => Ok(&COLLAB_FILTER_LDS_G8_C1),
        (FilterTranspose::Lds, 8, 2) => Ok(&COLLAB_FILTER_LDS_G8_C2),
        (FilterTranspose::Lds, 16, 1) => Ok(&COLLAB_FILTER_LDS_G16_C1),
        (FilterTranspose::Lds, 16, 2) => Ok(&COLLAB_FILTER_LDS_G16_C2),
        _ => {
            let variant = format!("transpose={transpose:?} groups={groups} channels={channels}");
            Err(GpuError::MissingVariant {
                name: "collab_filter",
                variant,
            })
        },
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

/// Builds the surviving specialisation constants for a `collab_filter` dispatch.
pub(crate) fn filter_spec(kernel: &KernelEntry, shape: &crate::tune::sites::CollabShape) -> Vec<u32> {
    let colour_spec = colour_table_spec();
    let all_spec = [
        shape.grid_frames,
        shape.width,
        shape.height,
        shape.refs_x,
        u32::from(shape.pooled),
        colour_spec[0],
        colour_spec[1],
        colour_spec[2],
        colour_spec[3],
        colour_spec[4],
        colour_spec[5],
    ];

    kernel.spec_ids.iter().map(|&id| all_spec[id as usize]).collect()
}

impl GpuClient {
    /// Queues one split collaborative filter pass over `launch` with `groups` 8-lane groups per
    /// workgroup using subgroup-shuffle transposes.
    pub fn run_collab_filter(&self, launch: &CollabFilterLaunch, groups: u32) -> Result<(), GpuError> {
        self.run_collab_filter_with(launch, groups, FilterTranspose::Shuffle)
    }

    /// Queues one split collaborative filter pass over `launch` with `groups` 8-lane groups per
    /// workgroup and the chosen `transpose` implementation.
    pub fn run_collab_filter_with(
        &self,
        launch: &CollabFilterLaunch,
        groups: u32,
        transpose: FilterTranspose,
    ) -> Result<(), GpuError> {
        let kernel = filter_kernel(groups, launch.channels, transpose)?;
        check_channels(kernel, launch.channels)?;

        let valid_grid = (launch.grid_frames == 2) | (launch.grid_frames == 4);
        if !valid_grid {
            let variant = format!("grid_frames={}", launch.grid_frames);
            return Err(GpuError::MissingVariant {
                name: kernel.name,
                variant,
            });
        }

        let refs_x = refs_along(launch.width);
        let refs_y = refs_along(launch.height);
        let refs = ref_count(launch.width, launch.height) as u64;
        let frame_pixels = u64::from(launch.width) * u64::from(launch.height);
        let min_slots = u64::from(launch.centre_slot) + 1;
        let channels = u64::from(launch.channels);

        let min_ring_bytes = min_slots * frame_pixels * channels * WORD_BYTES;
        let members_bytes = refs * u64::from(MEMBER_WORDS) * WORD_BYTES;
        let noise_bytes = u64::from(DERIVED_WORDS) * WORD_BYTES;
        let profile_bytes = 8 * WORD_BYTES;
        let kaiser_bytes = u64::from(PATCH_SIZE) * WORD_BYTES;
        let min_accum_bytes = min_ring_bytes;
        let min_wsum_bytes = min_slots * frame_pixels * WORD_BYTES;
        let group_weight_bytes = refs * WORD_BYTES;

        let ring_range = launch.ring.whole();
        let members_range = launch.members.whole();
        let noise_range = launch.noise.whole();
        let profile_range = launch.dct_profile.whole();
        let kaiser_range = launch.kaiser.whole();
        let accum_range = launch.accum.whole();
        let wsum_range = launch.wsum.whole();
        let weight_range = launch.group_weight.whole();

        check_bytes(kernel.name, "ring bytes", min_ring_bytes, ring_range)?;
        check_bytes(kernel.name, "members bytes", members_bytes, members_range)?;
        check_bytes(kernel.name, "noise bytes", noise_bytes, noise_range)?;
        check_bytes(kernel.name, "dct_profile bytes", profile_bytes, profile_range)?;
        check_bytes(kernel.name, "kaiser bytes", kaiser_bytes, kaiser_range)?;
        check_bytes(kernel.name, "accum bytes", min_accum_bytes, accum_range)?;
        check_bytes(kernel.name, "wsum bytes", min_wsum_bytes, wsum_range)?;
        check_bytes(
            kernel.name,
            "group_weight bytes",
            group_weight_bytes,
            weight_range,
        )?;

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

        let colour_spec = colour_table_spec();
        let spec = [
            launch.grid_frames,
            launch.width,
            launch.height,
            refs_x,
            u32::from(launch.pooled),
            colour_spec[0],
            colour_spec[1],
            colour_spec[2],
            colour_spec[3],
            colour_spec[4],
            colour_spec[5],
        ];
        let push = FilterPush {
            centre_slot: launch.centre_slot,
            lambda_ht: launch.lambda_ht,
            accum_scale: launch.accum_scale,
            pool_ratio: launch.pool_ratio,
            colour_scale: launch.colour_scale,
            colour_on: u32::from(launch.colour_on),
        };
        let bindings = [
            ring_range,
            launch.members.range(0, members_bytes),
            launch.neighbour_slots.whole(),
            launch.noise.range(0, noise_bytes),
            colour_gains_range,
            colour_means_range,
            noise_map_range,
            launch.dct_profile.range(0, profile_bytes),
            launch.kaiser.range(0, kaiser_bytes),
            accum_range,
            wsum_range,
            launch.group_weight.range(0, group_weight_bytes),
        ];
        let groups_x = fused_cubes_x(launch.width, groups);
        let (spec_buf, spec_len) = spec_values_stack(kernel, &spec)?;
        let spec_slice = &spec_buf[..spec_len];
        let dispatch = Launch {
            kernel,
            spec: spec_slice,
            push: bytemuck::bytes_of(&push),
            bindings: &bindings,
            groups: [groups_x, refs_y, 1],
        };

        self.dispatch(&dispatch)
    }
}
