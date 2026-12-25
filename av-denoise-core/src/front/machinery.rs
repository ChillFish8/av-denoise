use super::FrameFront;
#[cfg(test)]
use crate::gpu::MirroredBuffer;
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
#[cfg(any(test, feature = "bench-api"))]
use crate::options::ChannelMode;

/// Buffers and geometry a collaborative stage needs to read the ring.
pub(crate) struct RingView {
    /// The whole input ring, indexable by physical frame slot.
    pub input: GpuBuffer,
    /// The f16 search ring, when the denoiser has one.
    pub search_input: Option<GpuBuffer>,
    /// Motion fields, one per neighbour.
    pub mv_field: GpuBuffer,
    /// Per-block sub-pixel motion fields, one per neighbour, when enabled.
    pub subpixel_mv: Option<GpuBuffer>,
    /// Direct 1-step backward flow `B_{t->t-1}`, when enabled via `set_backward_flow(true)`.
    #[cfg_attr(not(test), expect(dead_code, reason = "consumed by Phase 3 IIR stabiliser"))]
    pub backward_flow: Option<crate::motion::flow::ring::BackwardFlow>,
    /// Per-block confidence, one plane per neighbour.
    pub confidence: GpuBuffer,
    /// Physical ring slot of the centre frame.
    pub centre_slot: u32,
    /// Physical ring slot of each neighbour in logical order, skipping the centre.
    #[cfg_attr(not(test), expect(dead_code, reason = "read by tests inspecting ring layout"))]
    pub neighbour_slots: Vec<u32>,
    /// The neighbour slots as a device table, one u32 per neighbour.
    pub neighbour_slots_buf: GpuBuffer,
    /// `i32` element stride between neighbours in `mv_field`.
    pub mv_stride: u32,
    /// `f32` element stride between neighbours in `confidence`.
    pub conf_stride: u32,
}

impl FrameFront {
    /// Runs the per-submit noise and motion estimates without an extra reference refine pyramid.
    pub(crate) fn submit_machinery(&mut self, center_t: u32) -> Result<Option<RingView>, anyhow::Error> {
        self.submit_machinery_with(center_t, None)
    }

    /// Runs the per-submit noise and motion estimates without launching any NLM kernel.
    pub(crate) fn submit_machinery_with(
        &mut self,
        center_t: u32,
        refine_pyramid: Option<&GpuBuffer>,
    ) -> Result<Option<RingView>, anyhow::Error> {
        debug_assert!(
            center_t < self.params.total_frames(),
            "center_t must be a logical ring position"
        );

        let total_frames = self.params.total_frames() as usize;
        if self.frames_loaded < total_frames {
            return Ok(None);
        }

        anyhow::ensure!(
            self.groups_on_motion_pass(),
            "submit_machinery requires motion compensation to be active"
        );

        let neighbour_slots = self.window_neighbour_slots(center_t);
        self.update_neighbour_slots(&neighbour_slots)?;

        if self.noise.is_measured() {
            self.update_noise_estimate(center_t)?;
        }

        let fields = self.gather_pass_fields_with(center_t, refine_pyramid)?;
        let grid = self.grouping_ctx();
        let view = RingView {
            input: self.input_buf.clone(),
            search_input: self.search_buf.clone(),
            mv_field: fields.vectors,
            subpixel_mv: fields.subpixel,
            backward_flow: fields.backward_flow,
            confidence: fields.confidence,
            centre_slot: self.phys_frame(center_t as i32),
            neighbour_slots,
            neighbour_slots_buf: self.neighbour_slots_buffer(),
            mv_stride: grid.mv_stride(),
            conf_stride: grid.conf_stride(),
        };

        Ok(Some(view))
    }

    /// Points the neighbour-slot table at `slots`, uploading only when they changed.
    pub(crate) fn update_neighbour_slots(&mut self, slots: &[u32]) -> Result<(), GpuError> {
        let Some(table) = self.neighbour_slots.as_mut() else {
            return Ok(());
        };

        let bytes = bytemuck::cast_slice(slots);
        table.update(&self.client, bytes)
    }

    /// The neighbour-slot table's buffer.
    pub(crate) fn neighbour_slots_buffer(&self) -> GpuBuffer {
        let table = self
            .neighbour_slots
            .as_ref()
            .expect("a temporal window has a neighbour-slot table");

        table.buffer().clone()
    }

    #[cfg(test)]
    pub(crate) fn neighbour_slots_for_test(&self) -> Option<&MirroredBuffer> {
        self.neighbour_slots.as_ref()
    }

    pub(crate) fn client(&self) -> &GpuClient {
        &self.client
    }

    pub(crate) fn input_ring(&self) -> &GpuBuffer {
        &self.input_buf
    }

    #[cfg(test)]
    pub(crate) fn search_ring(&self) -> Option<&GpuBuffer> {
        self.search_buf.as_ref()
    }

    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn frame_shape(&self) -> (u32, u32, ChannelMode) {
        (self.width, self.height, self.params.channels)
    }
}
