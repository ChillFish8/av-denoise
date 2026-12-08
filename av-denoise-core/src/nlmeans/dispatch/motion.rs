use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::engine::timing::{timed, units_per_span};
use crate::engine::{BLOCK_1D, MAX_GRID_1D};
use crate::motion::run_compensate;
use crate::nlmeans::denoiser::NlmDenoiser;
use crate::nlmeans::kernels::gpu_copy;

/// How far a front that reads luma motion searches around each mapped luma vector.
pub(in crate::nlmeans) const MAPPED_REFINE_RADIUS: u32 = 1;

/// The most dispatches one neighbour's warps queue.
const DISPATCHES_PER_WARPED_NEIGHBOUR: u32 = 2;

impl NlmDenoiser {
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

    /// The pyramid a front reading the luma pass refines its window on, the reference pyramid when
    /// one exists since it is cleaner.
    pub(in crate::nlmeans) fn window_pyramid(&self) -> &Handle {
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
    ///
    /// The centre slot is copied through unchanged so the temporal kernels read every slot the same
    /// way. The neighbour-slot table must already name the window's neighbours. It does nothing when
    /// motion compensation is off or there are no neighbours. The warps run in chunks that each fit
    /// one device span.
    pub(super) fn run_motion_compensation(&mut self, center_t: u32) -> Result<(), anyhow::Error> {
        if self.mc_ctx.is_none() || self.params.temporal_radius == 0 {
            return Ok(());
        }

        let client = self.client.clone();

        timed(&client, self, move |front| front.copy_centre_through(center_t));

        self.gather_window_fields(center_t)?;

        // Neighbours run from the furthest behind to the furthest ahead, skipping the centre, so
        // their motion-field indices stay contiguous.
        let offsets = self.neighbour_offsets(center_t);
        let per_span = units_per_span(DISPATCHES_PER_WARPED_NEIGHBOUR);
        for (chunk_index, chunk) in offsets.chunks(per_span).enumerate() {
            let first_idx = (chunk_index * per_span) as u32;
            timed(&client, self, move |front| {
                front.warp_neighbours(center_t, chunk, first_idx)
            })?;
        }

        Ok(())
    }

    /// Copies the centre slot unchanged into the compensated input and reference rings.
    fn copy_centre_through(&self, center_t: u32) {
        let compensated_input = self
            .compensated_input_buf
            .as_ref()
            .expect("compensated_input allocated when mc_ctx is Some");

        let centre_slot = self.phys_frame(center_t as i32);
        let channels = self.params.channels.count();

        copy_frame_into_slot_handle(
            &self.client,
            &self.input_buf,
            compensated_input,
            centre_slot as usize,
            self.params.total_frames(),
            self.width,
            self.height,
            channels,
        );
        if let (Some(ref_src), Some(ref_dst)) = (
            self.reference_buf.as_ref(),
            self.compensated_reference_buf.as_ref(),
        ) {
            copy_frame_into_slot_handle(
                &self.client,
                ref_src,
                ref_dst,
                centre_slot as usize,
                self.params.total_frames(),
                self.width,
                self.height,
                channels,
            );
        }
    }

    /// Shifts the neighbours at `offsets`, whose motion-field indices start at `first_idx`, into
    /// the compensated rings.
    ///
    /// Each 8x8 tile takes the vector of the nearest block on the pass's fine grid.
    fn warp_neighbours(&self, center_t: u32, offsets: &[i32], first_idx: u32) -> Result<(), anyhow::Error> {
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

        let indexed = (first_idx..).zip(offsets.iter());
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
///
/// Both rings are bound whole and the kernel picks the slot, because a slot's byte offset rarely
/// meets the GPU's `min_storage_buffer_offset_alignment`. It is a free function so the motion pass
/// can call it without re-borrowing the denoiser.
#[expect(
    clippy::too_many_arguments,
    reason = "the dispatch threads through every buffer and shape the kernel binds"
)]
fn copy_frame_into_slot_handle(
    client: &Client,
    src: &Handle,
    dst: &Handle,
    slot: usize,
    frame_count: u32,
    width: u32,
    height: u32,
    channels: u32,
) {
    let frame_size = width * height * channels;
    let ring_len = frame_count as usize * frame_size as usize;
    let offset = slot as u32 * frame_size;

    let grid = frame_size.div_ceil(BLOCK_1D).min(MAX_GRID_1D);
    let total_threads = grid * BLOCK_1D;
    let cube_count = CubeCount::new_1d(grid);
    let cube_dim = CubeDim::new_1d(BLOCK_1D);
    let src_handle = src.clone();
    let dst_handle = dst.clone();

    unsafe {
        let src_arg = BufferArg::from_raw_parts(src_handle, ring_len);
        let dst_arg = BufferArg::from_raw_parts(dst_handle, ring_len);

        gpu_copy::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            src_arg,
            dst_arg,
            offset,
            offset,
            frame_size,
            total_threads,
        );
    }
}
