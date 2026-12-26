use super::kernels::{StabiliseIirBindings, StabiliseIirGeometry, launch_stabilise_iir};
use super::{StabilisePreset, StabilizeStrength};
use crate::engine::BufferSize;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::MotionCtx;
use crate::motion::flow::ring::BackwardFlow;

/// Computes the element counts of every geometry-sized GPU buffer [Stabiliser::new] allocates.
pub(crate) fn stabilise_buffer_sizes(
    width: u32,
    height: u32,
    channels: u32,
    temporal_radius: u32,
    grid: &MotionCtx,
) -> Vec<BufferSize> {
    let ring_frames = 2 * u64::from(temporal_radius) + 1;
    let frame_elems = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(u64::from(channels)));
    let flow_words = grid.mv_field_bytes_per_neighbour() / WORD_BYTES;
    let saved_flow = flow_words.checked_mul(ring_frames);
    let conf_words = grid.confidence_bytes_per_neighbour() / WORD_BYTES;
    let saved_conf = conf_words.checked_mul(ring_frames);
    let flags_words = grid.align.pad_bytes(WORD_BYTES) / WORD_BYTES;
    let saved_flags = flags_words.checked_mul(ring_frames);

    vec![
        ("stabiliser output", frame_elems),
        ("stabiliser saved backward flow", saved_flow),
        ("stabiliser saved backward confidence", saved_conf),
        ("stabiliser saved pair flags", saved_flags),
    ]
}

/// Manages the 1-frame ping-pong IIR history and saved backward-flow ring for temporal stabilisation.
pub(crate) struct Stabiliser {
    geom: StabiliseIirGeometry,
    preset: StabilisePreset,
    ring_frames: u32,
    flow_slice_bytes: u64,
    flow_copy_bytes: u64,
    conf_slice_bytes: u64,
    conf_copy_bytes: u64,
    flags_slice_bytes: u64,
    saved_flow: GpuBuffer,
    saved_conf: GpuBuffer,
    saved_flags: GpuBuffer,
    saved_sigma: Vec<f32>,
    outputs: [GpuBuffer; 2],
    next_output_slot: usize,
    has_history: bool,
}

impl Stabiliser {
    /// Allocates the ping-pong history/output pair and storage-aligned saved backward-flow ring.
    pub(crate) fn new(
        client: &GpuClient,
        strength: StabilizeStrength,
        width: u32,
        height: u32,
        channels: u32,
        temporal_radius: u32,
        grid: &MotionCtx,
    ) -> Result<Self, GpuError> {
        let ring_frames = 2 * temporal_radius + 1;
        let geom = StabiliseIirGeometry {
            width,
            height,
            channels,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
        };
        let preset = strength.preset();

        let frame_bytes = u64::from(width) * u64::from(height) * u64::from(channels) * WORD_BYTES;
        let blocks = u64::from(grid.blocks_x) * u64::from(grid.blocks_y);
        let flow_slice_bytes = grid.mv_field_bytes_per_neighbour();
        let flow_copy_bytes = blocks * 2 * WORD_BYTES;
        let conf_slice_bytes = grid.confidence_bytes_per_neighbour();
        let conf_copy_bytes = blocks * WORD_BYTES;
        let flags_slice_bytes = grid.align.pad_bytes(WORD_BYTES);

        let saved_flow = client.alloc((u64::from(ring_frames) * flow_slice_bytes).max(WORD_BYTES))?;
        let saved_conf = client.alloc((u64::from(ring_frames) * conf_slice_bytes).max(WORD_BYTES))?;
        let saved_flags = client.alloc((u64::from(ring_frames) * flags_slice_bytes).max(WORD_BYTES))?;
        let output_0 = client.alloc(frame_bytes.max(WORD_BYTES))?;
        let output_1 = client.alloc(frame_bytes.max(WORD_BYTES))?;

        Ok(Self {
            geom,
            preset,
            ring_frames,
            flow_slice_bytes,
            flow_copy_bytes,
            conf_slice_bytes,
            conf_copy_bytes,
            flags_slice_bytes,
            saved_flow,
            saved_conf,
            saved_flags,
            saved_sigma: vec![0.0_f32; ring_frames as usize],
            outputs: [output_0, output_1],
            next_output_slot: 0,
            has_history: false,
        })
    }

    /// Saves the direct 1-step backward flow, confidence, pair flags, and noise sigma for `ring_slot`.
    pub(crate) fn save_backward_flow(
        &mut self,
        client: &GpuClient,
        ring_slot: u32,
        backward: &BackwardFlow,
        sigma_est: f32,
    ) -> Result<(), GpuError> {
        debug_assert!(
            ring_slot < self.ring_frames,
            "ring_slot {ring_slot} outside ring_frames {}",
            self.ring_frames
        );

        self.saved_sigma[ring_slot as usize] = sigma_est;

        let slot = u64::from(ring_slot);
        let flow_src = backward.flow.range(0, self.flow_copy_bytes);
        let flow_dst = self
            .saved_flow
            .range(slot * self.flow_slice_bytes, self.flow_copy_bytes);
        client.copy_range(flow_src, flow_dst)?;

        let conf_src = backward.confidence.range(0, self.conf_copy_bytes);
        let conf_dst = self
            .saved_conf
            .range(slot * self.conf_slice_bytes, self.conf_copy_bytes);
        client.copy_range(conf_src, conf_dst)?;

        let flags_src = backward.pair_flags.range(0, WORD_BYTES);
        let flags_dst = self.saved_flags.range(slot * self.flags_slice_bytes, WORD_BYTES);
        client.copy_range(flags_src, flags_dst)
    }

    /// Applies one recursive IIR stabilisation step to `denoised` using saved flow at `ring_slot`.
    pub(crate) fn stabilise_frame(
        &mut self,
        client: &GpuClient,
        ring_slot: u32,
        denoised: &GpuBuffer,
    ) -> Result<GpuBuffer, GpuError> {
        debug_assert!(
            ring_slot < self.ring_frames,
            "ring_slot {ring_slot} outside ring_frames {}",
            self.ring_frames
        );

        let slot = u64::from(ring_slot);
        let out_slot = self.next_output_slot;
        let hist_slot = 1 - out_slot;

        let flow_range = self
            .saved_flow
            .range(slot * self.flow_slice_bytes, self.flow_slice_bytes);
        let conf_range = self
            .saved_conf
            .range(slot * self.conf_slice_bytes, self.conf_slice_bytes);
        let flags_range = self.saved_flags.range(slot * self.flags_slice_bytes, WORD_BYTES);

        let sigma_est = self.saved_sigma[ring_slot as usize];

        launch_stabilise_iir(
            client,
            &self.geom,
            self.preset,
            sigma_est,
            self.has_history,
            StabiliseIirBindings {
                denoised: denoised.whole(),
                history: self.outputs[hist_slot].whole(),
                backward_flow: flow_range,
                confidence: conf_range,
                pair_flags: flags_range,
                output: self.outputs[out_slot].whole(),
            },
        )?;

        self.has_history = true;
        self.next_output_slot = hist_slot;

        Ok(self.outputs[out_slot].clone())
    }

    /// Drops history state while keeping all GPU buffer allocations.
    pub(crate) fn reset(&mut self) {
        self.saved_sigma.fill(0.0);
        self.next_output_slot = 0;
        self.has_history = false;
    }
}
