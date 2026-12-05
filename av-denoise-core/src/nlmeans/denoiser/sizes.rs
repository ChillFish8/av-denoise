use cubecl::prelude::*;

use super::noise::measured_noise_shape;
use super::{lookahead_depth_for, lookahead_frames, motion_pass_sizes};
pub(crate) use crate::engine::BufferSize;
use crate::engine::align::StorageAlign;
use crate::motion;
use crate::nlmeans::params::NlmParams;
use crate::noise::{
    IMMERKAER_BLOCK_X,
    IMMERKAER_BLOCK_Y,
    IMMERKAER_LANES,
    reading_buffer_sizes,
    temporal_stats_blocks,
    temporal_stats_record_len,
};

/// Bytes in one element of every buffer sized here, which all hold `f32`, `i32` or `u32`.
const ELEMENT_BYTES: u64 = 4;

/// The geometry-sized buffers of an [NlmDenoiser](super::NlmDenoiser) beyond its frame rings.
pub(crate) struct FrontSizes {
    pub buffers: Vec<BufferSize>,
}

fn times(count: Option<u64>, factor: u64) -> Option<u64> {
    count.and_then(|count| count.checked_mul(factor))
}

/// Elements in `slots` slots of `slot_bytes` bytes each.
fn slot_ring(slot_bytes: Option<u64>, slots: u64) -> Option<u64> {
    let ring_bytes = times(slot_bytes, slots);
    ring_bytes.map(|bytes| bytes / ELEMENT_BYTES)
}

fn padded_slot_bytes(elements: Option<u64>, align: StorageAlign) -> Option<u64> {
    let bytes = times(elements, ELEMENT_BYTES);
    bytes.and_then(|bytes| align.checked_pad_bytes(bytes))
}

/// Elements in a pyramid ring of `slots` frames, padded per level like the allocation.
fn pyramid_ring(width: u32, height: u32, levels: u32, align: StorageAlign, slots: u64) -> Option<u64> {
    let per_frame = motion::pyramid_pixels_per_frame(width, height, levels, align);
    let per_frame = u64::try_from(per_frame).ok();

    times(per_frame, slots)
}

/// The element count of every buffer [NlmDenoiser::new](super::NlmDenoiser::new) sizes from the frame,
/// other than the frame rings.
///
/// It also counts the noise buffers only the reading setters allocate, which are far smaller than
/// the frame ring, and the motion pass's buffers. With `reads_luma_motion`, the motion buffers are
/// those a front that refines the luma pass's motion keeps.
///
/// Each count repeats its allocation's formula in checked `u64`. The geometry must have passed
/// [PassGeometry::check_ring_fits](crate::engine::PassGeometry::check_ring_fits) for the frame ring, which
/// keeps the pixel count within `u32` so the shared size helpers called here cannot overflow.
pub(crate) fn front_buffer_sizes(
    client: &Client,
    params: &NlmParams,
    width: u32,
    height: u32,
    reads_luma_motion: bool,
) -> FrontSizes {
    let align = StorageAlign::from_client(client);
    let channels = params.channels.count();
    let total_frames = u64::from(params.total_frames());
    let mut buffers = Vec::new();

    let noise_shape = measured_noise_shape(params, width, height, align);
    let held_frames = lookahead_frames(params.temporal_radius);
    let lookahead_frames = u64::from(held_frames);
    if noise_shape.is_some() {
        let pixels = u64::from(width).checked_mul(u64::from(height));
        let frame_len = times(pixels, u64::from(channels));
        let lookahead = times(frame_len, lookahead_frames);
        buffers.push(("noise look-ahead ring", lookahead));

        let cubes_x = u64::from(width.div_ceil(IMMERKAER_BLOCK_X));
        let cubes_y = u64::from(height.div_ceil(IMMERKAER_BLOCK_Y));
        let lanes = u64::from(IMMERKAER_LANES);
        let partials = times(cubes_x.checked_mul(cubes_y), lanes);
        let slot_bytes = padded_slot_bytes(partials, align);
        let ring = slot_ring(slot_bytes, lookahead_frames);
        buffers.push(("noise partials ring", ring));
    }

    if noise_shape.is_some_and(|shape| shape.temporal) {
        let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
        let blocks = u64::from(blocks_x).checked_mul(u64::from(blocks_y));
        let record_len = u64::from(temporal_stats_record_len(channels));
        let slot_len = times(blocks, record_len);
        let slot_bytes = padded_slot_bytes(slot_len, align);
        let ring = slot_ring(slot_bytes, lookahead_frames);
        buffers.push(("temporal stats ring", ring));
    }

    if let Some(shape) = noise_shape {
        let reading_buffers = reading_buffer_sizes(shape);
        buffers.extend(reading_buffers);
    }

    let motion_active = params.motion_compensation.is_active() && params.temporal_radius > 0;
    if !motion_active {
        return FrontSizes { buffers };
    }

    // A front that refines the luma pass's motion keeps one full-resolution level per frame.
    if reads_luma_motion {
        let pyramid = pyramid_ring(width, height, 1, align, total_frames);
        buffers.push(("motion pyramid ring", pyramid));

        if noise_shape.is_some() {
            let lookahead_pyramid = pyramid_ring(width, height, 1, align, lookahead_frames);
            buffers.push(("look-ahead pyramid ring", lookahead_pyramid));
        }
    }

    let radius = params.temporal_radius;
    let lookahead = lookahead_depth_for(params) as u32;
    let pass_buffers = motion_pass_sizes(client, width, height, radius, lookahead, reads_luma_motion);
    buffers.extend(pass_buffers);

    FrontSizes { buffers }
}

/// Rejects the first buffer that would hold more than `u32::MAX` elements, naming it.
pub(crate) fn check_u32_indexable(buffers: &[BufferSize]) -> Result<(), String> {
    for (name, elements) in buffers {
        let fits = elements.is_some_and(|elements| elements <= u64::from(u32::MAX));
        if !fits {
            return Err(format!("the {name} would hold more than u32::MAX elements"));
        }
    }

    Ok(())
}
