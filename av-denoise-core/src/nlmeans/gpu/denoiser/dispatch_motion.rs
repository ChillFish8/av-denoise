use super::GpuNlmDenoiser;
use crate::engine::gpu_timing::gpu_timed;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::gpu::compensate::run_compensate;

/// How far a front that reads luma motion searches around each mapped luma vector.
pub(in crate::nlmeans) const MAPPED_REFINE_RADIUS: u32 = 1;

impl GpuNlmDenoiser {
    /// Each neighbour's physical slot for a pass centred on `center_t`, in logical order skipping
    /// the centre.
    pub(crate) fn window_neighbour_slots(&self, center_t: u32) -> Vec<u32> {
        let frame_count = self.params.total_frames();
        let mut slots = Vec::with_capacity((frame_count - 1) as usize);

        for logical in 0..frame_count {
            if logical == center_t {
                continue;
            }

            let slot = self.ring_slot(logical);
            slots.push(slot);
        }

        slots
    }

    /// The temporal offset of every neighbour of logical position `center_t`, oldest first.
    fn neighbour_offsets(&self, center_t: u32) -> Vec<i32> {
        let frame_count = self.params.total_frames();

        (0..frame_count)
            .filter(|&logical| logical != center_t)
            .map(|logical| logical as i32 - center_t as i32)
            .collect()
    }

    /// The pyramid a front reading the luma pass refines its window on.
    pub(in crate::nlmeans) fn window_pyramid(&self) -> &GpuBuffer {
        let pyramid_input = self
            .pyramid_input
            .as_ref()
            .expect("a front reading the luma pass has a pyramid");

        self.pyramid_reference.as_ref().unwrap_or(pyramid_input)
    }

    /// Gathers the window's fields from the shared motion pass, when the front compensates motion.
    pub(super) fn gather_window_fields(&mut self, center_t: u32) -> Result<(), anyhow::Error> {
        if self.mc_ctx.is_none() {
            return Ok(());
        }

        let fields = self.gather_pass_fields(center_t)?;
        self.window_fields = Some(fields);

        Ok(())
    }

    /// Gathers each neighbour's motion from the shared motion pass and shifts it into the
    /// compensated rings.
    pub(super) fn run_motion_compensation(&mut self, center_t: u32) -> Result<(), anyhow::Error> {
        if self.mc_ctx.is_none() || self.params.temporal_radius == 0 {
            return Ok(());
        }

        let client = self.client.clone();

        gpu_timed(&client, self, move |front| front.copy_centre_through(center_t))?;

        self.gather_window_fields(center_t)?;

        let offsets = self.neighbour_offsets(center_t);
        gpu_timed(&client, self, move |front| {
            front.warp_neighbours(center_t, &offsets)
        })
    }

    /// Copies the centre slot unchanged into the compensated input and reference rings.
    fn copy_centre_through(&self, center_t: u32) -> Result<(), GpuError> {
        let compensated_input = self
            .compensated_input_buf
            .as_ref()
            .expect("compensated_input allocated when mc_ctx is Some");

        let centre_slot = self.phys_frame(center_t as i32);
        let channels = self.params.channels.count();

        copy_frame_into_slot_buffer(
            &self.client,
            &self.input_buf,
            compensated_input,
            centre_slot as usize,
            self.width,
            self.height,
            channels,
        )?;

        if let (Some(ref_src), Some(ref_dst)) = (
            self.reference_buf.as_ref(),
            self.compensated_reference_buf.as_ref(),
        ) {
            copy_frame_into_slot_buffer(
                &self.client,
                ref_src,
                ref_dst,
                centre_slot as usize,
                self.width,
                self.height,
                channels,
            )?;
        }

        Ok(())
    }

    /// Shifts the neighbours at `offsets` into the compensated rings.
    fn warp_neighbours(&self, center_t: u32, offsets: &[i32]) -> Result<(), anyhow::Error> {
        let motion_ctx = self
            .mc_ctx
            .as_ref()
            .expect("motion compensation runs only with motion compensation active");
        let fields = self
            .window_fields
            .as_ref()
            .expect("the window's fields are gathered before its warps");

        let frame_count = self.params.total_frames();
        let channels = self.params.channels.count();
        let mv_field = &fields.vectors;
        let compensated_input = self
            .compensated_input_buf
            .as_ref()
            .expect("compensated_input allocated when mc_ctx is Some");

        let indexed = (0u32..).zip(offsets.iter());
        for (neighbour_idx, &k) in indexed {
            let neighbour_slot = self.phys_frame(center_t as i32 + k);

            run_compensate(
                &self.client,
                motion_ctx,
                channels,
                self.width,
                self.height,
                frame_count,
                neighbour_slot,
                neighbour_idx,
                &self.input_buf,
                compensated_input,
                mv_field,
            )?;

            if let (Some(ref_src), Some(ref_dst)) = (
                self.reference_buf.as_ref(),
                self.compensated_reference_buf.as_ref(),
            ) {
                run_compensate(
                    &self.client,
                    motion_ctx,
                    channels,
                    self.width,
                    self.height,
                    frame_count,
                    neighbour_slot,
                    neighbour_idx,
                    ref_src,
                    ref_dst,
                    mv_field,
                )?;
            }
        }

        Ok(())
    }
}

/// Copies one frame from a slot of `src` into the same slot of `dst`, which share a ring layout.
fn copy_frame_into_slot_buffer(
    client: &GpuClient,
    src: &GpuBuffer,
    dst: &GpuBuffer,
    slot: usize,
    width: u32,
    height: u32,
    channels: u32,
) -> Result<(), GpuError> {
    let pixels = u64::from(width) * u64::from(height);
    let frame_bytes = pixels * u64::from(channels) * WORD_BYTES;
    let byte_offset = slot as u64 * frame_bytes;
    let source_range = src.range(byte_offset, frame_bytes);
    let target_range = dst.range(byte_offset, frame_bytes);

    client.copy_range(source_range, target_range)
}
