use super::Nl4dDenoiser;
use crate::engine::align::StorageAlign;
use crate::front::BufferSize;
use crate::gpu::{GpuClient, GpuError};
use crate::grain::MeasuredPlanes;
use crate::grain::consts::{
    CHROMA_SIGMA_LEN,
    LUMA_SIGMA_LEN,
    PARTIAL_LEN,
    REMOVED_PARTIAL_LEN,
    cell_count,
    spatial_cell_count,
};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::params::Nl4dParams;
use crate::options::ChannelMode;

/// The planes a pass over `channels` measures grain on, or `None` without grain data.
pub(super) fn grain_planes(params: &Nl4dParams, channels: ChannelMode) -> Option<MeasuredPlanes> {
    if !params.grain_data {
        return None;
    }

    let planes = match channels {
        ChannelMode::Luma => MeasuredPlanes::Luma,
        ChannelMode::Chroma => MeasuredPlanes::Chroma,
    };

    Some(planes)
}

/// Geometry-sized GPU buffers allocated for grain export beyond the frame rings.
pub(super) fn grain_buffer_sizes(
    client: &GpuClient,
    params: &Nl4dParams,
    width: u32,
    height: u32,
) -> Vec<BufferSize> {
    let mut buffers = Vec::new();
    if !params.grain_data {
        return buffers;
    }

    let align = StorageAlign::from_gpu_client(client);
    let grid = fine_motion_ctx(width, height, 0, align);
    let blocks = u64::from(grid.blocks_x) * u64::from(grid.blocks_y);
    let ring_frames = 1 + 2 * u64::from(params.temporal_radius);
    let saved_mv = blocks.checked_mul(2 * ring_frames);
    buffers.push(("grain saved vectors", saved_mv));

    let spatial_partials = spatial_cell_count(width, height).checked_mul(PARTIAL_LEN as u64);
    buffers.push(("grain spatial partials", spatial_partials));

    let removed_partials = cell_count(width, height).checked_mul(REMOVED_PARTIAL_LEN as u64);
    buffers.push(("grain removed partials", removed_partials));

    if params.grain_persistence
        && let Some(planes) = grain_planes(params, params.channels)
    {
        let (history, partials) = planes.buffer_lens(width, height);
        buffers.push(("grain persistence history", Some(history)));
        buffers.push(("grain persistence partials", Some(partials)));
    }

    buffers
}

impl Nl4dDenoiser {
    pub(super) fn keep_pass_grain(
        &mut self,
        centre_slot: u32,
        centre: u32,
        last_real: u32,
    ) -> Result<(), GpuError> {
        let Some(grain) = self.grain.as_mut() else {
            return Ok(());
        };

        let fields = self
            .last_fields
            .as_ref()
            .expect("a pass ran before its vectors are saved");
        let next_neighbour = (centre < last_real).then_some(centre);
        let client = self.front.client();
        grain.save_vectors(client, fields, centre_slot, next_neighbour)?;

        let reading = self.front.scene().and_then(|scene| scene.last_reading());
        let persist_hints = self.front.scene().and_then(|scene| scene.last_persist_sigmas());
        let pinned = self.front.pinned_sigma().unwrap_or(0.0);
        let calm_weight = reading.map_or(1.0_f32, |(_, _, calm)| calm);
        grain.keep_calm(calm_weight, centre_slot);
        grain.keep_persist_hints(persist_hints.unwrap_or([pinned; 2]), centre_slot);

        match self.channels {
            ChannelMode::Luma => {
                let values = match reading {
                    Some((sigmas, curves, _)) => [
                        sigmas[0],
                        curves[0][0],
                        curves[0][1],
                        curves[0][2],
                        curves[0][3],
                        curves[0][4],
                    ],
                    None => [pinned; LUMA_SIGMA_LEN],
                };
                grain.keep_sigma(&values, centre_slot);
            },
            ChannelMode::Chroma => {
                let values = match reading {
                    Some((sigmas, curves, _)) => [
                        sigmas[0],
                        sigmas[1],
                        curves[0][0],
                        curves[0][1],
                        curves[0][2],
                        curves[0][3],
                        curves[0][4],
                        curves[1][0],
                        curves[1][1],
                        curves[1][2],
                        curves[1][3],
                        curves[1][4],
                    ],
                    None => [pinned; CHROMA_SIGMA_LEN],
                };
                grain.keep_sigma(&values, centre_slot);
            },
        }

        Ok(())
    }

    pub(super) fn measure_grain(
        &mut self,
        slot_t: u32,
        slot_next: Option<u32>,
        output_slot: usize,
        stream_frame: u32,
    ) -> Result<(), GpuError> {
        let Some(grain) = self.grain.as_mut() else {
            return Ok(());
        };

        let client = self.front.client();
        let input = self.front.input_ring();
        grain.measure(
            client,
            input,
            &self.outputs,
            slot_t,
            slot_next,
            output_slot,
            stream_frame,
        )
    }
}
