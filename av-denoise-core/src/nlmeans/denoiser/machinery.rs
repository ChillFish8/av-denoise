use cubecl::prelude::*;
use cubecl::server::Handle;

use super::NlmDenoiser;
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
use crate::nlmeans::mirror::MirroredBuffer;
use crate::nlmeans::params::ChannelMode;

/// Handles and geometry a collaborative stage needs to read the ring.
///
/// The handles view the denoiser's own buffers and stay valid until the next push or machinery
/// step reuses their slots.
#[expect(dead_code, reason = "CubeCL legacy removed in Wave 4")]
pub(crate) struct RingView {
    /// The whole input ring, indexable by physical frame slot.
    pub input: Handle,
    /// The f16 search ring, when the denoiser has one.
    pub search_input: Option<Handle>,
    /// Motion fields, one per neighbour.
    pub mv_field: Handle,
    /// Per-block confidence, one plane per neighbour.
    pub confidence: Handle,
    /// Physical ring slot of the centre frame.
    pub centre_slot: u32,
    /// Physical ring slot of each neighbour in logical order, skipping the centre.
    pub neighbour_slots: Vec<u32>,
    /// The neighbour slots as a device table, one u32 per neighbour.
    pub neighbour_slots_buf: Handle,
    /// `i32` element stride between neighbours in `mv_field`.
    pub mv_stride: u32,
    /// `f32` element stride between neighbours in `confidence`.
    pub conf_stride: u32,
}

#[cfg_attr(not(test), expect(dead_code, reason = "CubeCL legacy removed in Wave 4"))]
impl NlmDenoiser {
    /// Runs the per-submit noise and motion estimates without launching any NLM kernel.
    ///
    /// The view is centred on logical ring position `center_t` and reads the unshifted input ring
    /// with the motion pass's fields. Returns `Ok(None)` while the window is still filling.
    ///
    /// # Errors
    ///
    /// Returns an error unless motion compensation is active.
    pub(crate) fn submit_machinery(&mut self, center_t: u32) -> Result<Option<RingView>, anyhow::Error> {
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

        // The table upload comes before the first motion dispatch, because an upload ends a device
        // span's timed pass.
        let neighbour_slots = self.window_neighbour_slots(center_t);
        self.update_neighbour_slots(&neighbour_slots);

        // The look-ahead has read every frame the window reaches, so the fold runs first.
        if self.noise.is_measured() {
            self.update_noise_estimate(center_t)?;
        }

        let fields = self.gather_pass_fields(center_t)?;
        let grid = self.grouping_ctx();
        let view = RingView {
            input: self.input_buf.clone(),
            search_input: self.search_buf.clone(),
            mv_field: fields.vectors,
            confidence: fields.confidence,
            centre_slot: self.phys_frame(center_t as i32),
            neighbour_slots,
            neighbour_slots_buf: self.neighbour_slots_handle(),
            mv_stride: grid.mv_stride(),
            conf_stride: grid.conf_stride(),
        };

        Ok(Some(view))
    }

    /// Points the neighbour-slot table at `slots`, uploading only when they changed.
    pub(in crate::nlmeans) fn update_neighbour_slots(&mut self, slots: &[u32]) {
        let Some(table) = self.neighbour_slots.as_mut() else {
            return;
        };

        let bytes = u32::as_bytes(slots);
        table.update(&self.client, bytes);
    }

    /// The neighbour-slot table's handle.
    ///
    /// # Panics
    ///
    /// Panics unless the temporal radius is above 0.
    pub(crate) fn neighbour_slots_handle(&self) -> Handle {
        let table = self
            .neighbour_slots
            .as_ref()
            .expect("a temporal window has a neighbour-slot table");

        table.handle().clone()
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn neighbour_slots_for_test(&self) -> Option<&MirroredBuffer> {
        self.neighbour_slots.as_ref()
    }

    pub(crate) fn compute_client(&self) -> &Client {
        &self.client
    }

    pub(crate) fn input_ring(&self) -> &Handle {
        &self.input_buf
    }

    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn search_ring(&self) -> Option<&Handle> {
        self.search_buf.as_ref()
    }

    pub(crate) fn frame_shape(&self) -> (u32, u32, ChannelMode) {
        (self.width, self.height, self.params.channels)
    }
}
