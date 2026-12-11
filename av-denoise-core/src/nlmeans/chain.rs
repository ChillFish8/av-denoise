use super::distance::{run_distance, run_distance_pair};
use super::pixel::{AccumulateShape, run_accumulate, run_finish};
use super::separable::{
    run_horizontal_sum,
    run_horizontal_sum_pair,
    run_vertical_weight,
    run_vweight_pair_accumulate,
};
use super::window::{WindowLaunch, WindowRadii};
use super::zero::zero_accumulators;
use super::{AccumBuffers, ConfidenceViews, NlmGeometry};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::neighbour_idx_for_k;
use crate::nlmeans::params::NlmParams;
use crate::noise::{DERIVED_H2_INV_NORM, DERIVED_PILOT_H2_INV_NORM, spatial_offset_index};
use crate::tune::sites::WindowCandidate;

/// Motion confidence planes for every temporal neighbour of a chain.
pub struct ChainConfidence {
    /// One aligned confidence plane per neighbour in `neighbour_idx_for_k` order.
    pub buffer: GpuBuffer,
    /// Words between consecutive neighbour planes, aligned to device storage alignment.
    pub slot_words: u32,
    /// Pixels between neighbouring motion blocks.
    pub step: u32,
    /// Motion blocks across the frame.
    pub blocks_x: u32,
    /// Motion blocks down the frame.
    pub blocks_y: u32,
}

impl ChainConfidence {
    /// The forward and backward confidence views for temporal offset `q_k`.
    pub fn views(&self, temporal_radius: u32, q_k: i32) -> ConfidenceViews<'_> {
        let forward_idx = neighbour_idx_for_k(temporal_radius, q_k);
        let backward_idx = neighbour_idx_for_k(temporal_radius, -q_k);
        let slot_bytes = u64::from(self.slot_words) * WORD_BYTES;
        let plane_bytes = u64::from(self.blocks_x * self.blocks_y) * WORD_BYTES;
        let forward_offset = u64::from(forward_idx) * slot_bytes;
        let backward_offset = u64::from(backward_idx) * slot_bytes;

        ConfidenceViews {
            forward: self.buffer.range(forward_offset, plane_bytes),
            backward: self.buffer.range(backward_offset, plane_bytes),
            step: self.step,
            blocks_x: self.blocks_x,
            blocks_y: self.blocks_y,
        }
    }
}

/// Host-uploaded rings, tables and optional confidence shared by the rust-gpu nlmeans chains.
pub struct ChainInputs {
    /// Size and channels of each frame in the rings.
    pub geometry: NlmGeometry,
    /// The input frame ring, one slot per frame in the temporal window.
    pub input_ring: GpuBuffer,
    /// The optional reference frame ring read by distance kernels.
    pub reference_ring: Option<GpuBuffer>,
    /// The derived noise words.
    pub noise: GpuBuffer,
    /// The spatial noise offset lookup table.
    pub spatial_offsets: GpuBuffer,
    /// The pilot noise offset lookup table.
    pub pilot_offsets: GpuBuffer,
    /// The optional motion confidence planes for temporal neighbours.
    pub confidence: Option<ChainConfidence>,
    /// The physical ring slot of logical frame 0.
    pub ring_start: u32,
}

/// Reusable device scratch buffers for running nlmeans chains without per-launch allocations.
pub struct ChainScratch {
    /// Running weighted sums cleared at the start of every chain.
    pub accum: AccumBuffers,
    /// Single-frame output buffer written by `nlm_finish`.
    pub output: GpuBuffer,
    /// Forward raw distance plane for the separable chain.
    pub raw_fwd: GpuBuffer,
    /// Backward raw distance plane for the separable chain.
    pub raw_bwd: GpuBuffer,
    /// Forward horizontal sum plane for the separable chain.
    pub tmp_hsum: GpuBuffer,
    /// Backward horizontal sum plane for the separable chain.
    pub tmp_hsum_bwd: GpuBuffer,
    /// Weight plane for the separable same-frame step.
    pub weight_buf: GpuBuffer,
}

impl ChainScratch {
    /// Allocates device-only scratch and output buffers for frames of `geometry`.
    pub fn alloc(client: &GpuClient, geometry: NlmGeometry) -> Result<ChainScratch, GpuError> {
        let frame_bytes = geometry.frame_words() * WORD_BYTES;
        let pixel_bytes = geometry.pixels() * WORD_BYTES;

        let accum = AccumBuffers::alloc(client, geometry)?;
        let output = client.alloc(frame_bytes)?;
        let raw_fwd = client.alloc(pixel_bytes)?;
        let raw_bwd = client.alloc(pixel_bytes)?;
        let tmp_hsum = client.alloc(pixel_bytes)?;
        let tmp_hsum_bwd = client.alloc(pixel_bytes)?;
        let weight_buf = client.alloc(pixel_bytes)?;

        Ok(ChainScratch {
            accum,
            output,
            raw_fwd,
            raw_bwd,
            tmp_hsum,
            tmp_hsum_bwd,
            weight_buf,
        })
    }
}

/// Every `(q_k, q_y, q_x)` search offset the separable chain visits, in launch order.
pub fn separable_offsets(temporal_radius: u32, search_radius: u32) -> Vec<(i32, i32, i32)> {
    let radius = search_radius as i32;
    let window_side = 2 * radius + 1;
    let window_area = window_side * window_side;
    let k_start = -(temporal_radius as i32);

    let mut offsets = Vec::new();
    for q_k in k_start..=0 {
        for q_y in -radius..=radius {
            for q_x in -radius..=radius {
                let linear = q_k * window_area + q_y * window_side + q_x;
                if linear < 0 {
                    offsets.push((q_k, q_y, q_x));
                }
            }
        }
    }

    offsets
}

/// The physical ring slot of a logical frame index within the temporal window.
fn phys_frame(ring_start: u32, total_frames: u32, logical: i32) -> u32 {
    let frames = total_frames as i32;
    let wrapped = logical.rem_euclid(frames);
    let start = ring_start as i32;

    (start + wrapped).rem_euclid(frames) as u32
}

/// Runs the windowed main nlmeans chain into `accum` and `output`.
pub fn run_main_chain_into(
    client: &GpuClient,
    inputs: &ChainInputs,
    params: &NlmParams,
    accum: &AccumBuffers,
    output: &GpuBuffer,
) -> Result<(), GpuError> {
    let temporal_radius = params.temporal_radius;
    let total_frames = 1 + 2 * temporal_radius;
    let center_t = temporal_radius as i32;
    let frame_t = phys_frame(inputs.ring_start, total_frames, center_t);
    let radii = WindowRadii {
        patch_radius: params.patch_radius,
        search_radius: params.search_radius,
    };

    zero_accumulators(client, accum)?;

    let launch = WindowLaunch {
        candidate: WindowCandidate::Block32x8,
        geometry: inputs.geometry,
        radii,
        input: &inputs.input_ring,
        reference: inputs.reference_ring.as_ref(),
        noise: &inputs.noise,
        frame_t,
        h2_field: DERIVED_H2_INV_NORM,
    };

    let k_start = -(temporal_radius as i32);
    for q_k in k_start..0 {
        let frame_fwd = phys_frame(inputs.ring_start, total_frames, center_t + q_k);
        let frame_bwd = phys_frame(inputs.ring_start, total_frames, center_t - q_k);
        let confidence = inputs
            .confidence
            .as_ref()
            .map(|conf| conf.views(temporal_radius, q_k));
        launch.pair(client, (frame_fwd, frame_bwd), confidence, accum)?;
    }

    launch.single(client, &inputs.spatial_offsets, accum)?;

    run_finish(
        client,
        inputs.geometry,
        &inputs.input_ring,
        output,
        accum,
        frame_t,
        0,
        params.self_weight,
    )
}

/// Runs the windowed main nlmeans chain and returns the denoised output frame.
pub fn run_main_chain(
    client: &GpuClient,
    inputs: &ChainInputs,
    params: &NlmParams,
) -> Result<GpuBuffer, GpuError> {
    let accum = AccumBuffers::alloc(client, inputs.geometry)?;
    let frame_bytes = inputs.geometry.frame_words() * WORD_BYTES;
    let output = client.alloc(frame_bytes)?;

    run_main_chain_into(client, inputs, params, &accum, &output)?;

    Ok(output)
}

/// Runs the separable nlmeans chain into `scratch`.
pub fn run_separable_chain_into(
    client: &GpuClient,
    inputs: &ChainInputs,
    params: &NlmParams,
    scratch: &ChainScratch,
) -> Result<(), GpuError> {
    let geometry = inputs.geometry;
    let temporal_radius = params.temporal_radius;
    let total_frames = 1 + 2 * temporal_radius;
    let center_t = temporal_radius as i32;
    let frame_t = phys_frame(inputs.ring_start, total_frames, center_t);
    let patch_radius = params.patch_radius;
    let search_radius = params.search_radius;
    let dist_frames = inputs.reference_ring.as_ref().unwrap_or(&inputs.input_ring);

    zero_accumulators(client, &scratch.accum)?;

    let offsets = separable_offsets(temporal_radius, search_radius);
    for (q_k, q_y, q_x) in offsets {
        if q_k == 0 {
            run_distance(
                client,
                geometry,
                dist_frames,
                &scratch.raw_fwd,
                frame_t,
                (q_x, q_y),
            )?;
            run_horizontal_sum(
                client,
                geometry,
                patch_radius,
                &scratch.raw_fwd,
                &scratch.tmp_hsum,
            )?;

            let offset_index = spatial_offset_index(search_radius, q_x, q_y);
            run_vertical_weight(
                client,
                geometry,
                patch_radius,
                &scratch.tmp_hsum,
                &scratch.weight_buf,
                &inputs.noise,
                &inputs.spatial_offsets,
                offset_index,
            )?;
            run_accumulate(
                client,
                AccumulateShape::Thin32x16,
                geometry,
                &inputs.input_ring,
                &scratch.weight_buf,
                &scratch.accum,
                frame_t,
                (q_x, q_y),
            )?;
        } else {
            let frame_fwd = phys_frame(inputs.ring_start, total_frames, center_t + q_k);
            let frame_bwd = phys_frame(inputs.ring_start, total_frames, center_t - q_k);
            run_distance_pair(
                client,
                geometry,
                dist_frames,
                &scratch.raw_fwd,
                &scratch.raw_bwd,
                frame_t,
                frame_fwd,
                frame_bwd,
                (q_x, q_y),
            )?;
            run_horizontal_sum_pair(
                client,
                geometry,
                patch_radius,
                &scratch.raw_fwd,
                &scratch.raw_bwd,
                &scratch.tmp_hsum,
                &scratch.tmp_hsum_bwd,
            )?;

            let confidence = inputs
                .confidence
                .as_ref()
                .map(|conf| conf.views(temporal_radius, q_k));
            run_vweight_pair_accumulate(
                client,
                geometry,
                patch_radius,
                &scratch.tmp_hsum,
                &scratch.tmp_hsum_bwd,
                &inputs.input_ring,
                &scratch.accum,
                confidence,
                &inputs.noise,
                (frame_fwd, frame_bwd),
                (q_x, q_y),
            )?;
        }
    }

    run_finish(
        client,
        geometry,
        &inputs.input_ring,
        &scratch.output,
        &scratch.accum,
        frame_t,
        0,
        params.self_weight,
    )
}

/// Runs the separable nlmeans chain and returns the denoised output frame.
pub fn run_separable_chain(
    client: &GpuClient,
    inputs: &ChainInputs,
    params: &NlmParams,
) -> Result<GpuBuffer, GpuError> {
    let scratch = ChainScratch::alloc(client, inputs.geometry)?;

    run_separable_chain_into(client, inputs, params, &scratch)?;

    Ok(scratch.output)
}

/// Runs the spatial pilot chain for `slot` into `slot` of `reference_ring` using `accum`.
pub fn run_pilot_chain_into(
    client: &GpuClient,
    inputs: &ChainInputs,
    params: &NlmParams,
    slot: u32,
    reference_ring: &GpuBuffer,
    accum: &AccumBuffers,
) -> Result<(), GpuError> {
    let radii = WindowRadii {
        patch_radius: params.patch_radius,
        search_radius: params.search_radius,
    };

    zero_accumulators(client, accum)?;

    let launch = WindowLaunch {
        candidate: WindowCandidate::Block32x8,
        geometry: inputs.geometry,
        radii,
        input: &inputs.input_ring,
        reference: None,
        noise: &inputs.noise,
        frame_t: slot,
        h2_field: DERIVED_PILOT_H2_INV_NORM,
    };
    launch.single(client, &inputs.pilot_offsets, accum)?;

    run_finish(
        client,
        inputs.geometry,
        &inputs.input_ring,
        reference_ring,
        accum,
        slot,
        slot,
        params.self_weight,
    )
}

/// Runs the spatial pilot chain for `slot`, writing the denoised frame into `slot` of
/// `reference_ring`.
pub fn run_pilot_chain(
    client: &GpuClient,
    inputs: &ChainInputs,
    params: &NlmParams,
    slot: u32,
    reference_ring: &GpuBuffer,
) -> Result<(), GpuError> {
    let accum = AccumBuffers::alloc(client, inputs.geometry)?;

    run_pilot_chain_into(client, inputs, params, slot, reference_ring, &accum)
}
