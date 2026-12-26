use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::grain::GrainGeometry;
pub use crate::grain::kernels::run_grain_reduce_partials;
use crate::grain::kernels::{
    GrainFrame,
    PassFields,
    SavedVectors,
    TableBuffers,
    TablePlan,
    run_grain_measure,
    run_grain_save_vectors,
};
use crate::grain::persistence::{PersistPlan, ProjectFrame, run_grain_project};
pub use crate::grain::persistence::{persist_blocks, run_grain_persist, run_grain_persist_reduce};
use crate::nl4d::StabilizeStrength;
use crate::nl4d::stabilise::kernels::{StabiliseIirBindings, StabiliseIirGeometry, launch_stabilise_iir};

/// The plane a benched grain kernel runs on.
#[derive(Debug, Clone, Copy)]
pub struct GrainBenchPlane {
    /// The plane width in pixels.
    pub width: u32,
    /// The plane height in pixels.
    pub height: u32,
    /// Interleaved samples per pixel.
    pub channels: u32,
    /// The motion grid's step.
    pub step: u32,
    /// Frames in the noisy ring and the saved vectors ring.
    pub ring_frames: u32,
}

impl GrainBenchPlane {
    fn geometry(&self) -> GrainGeometry {
        GrainGeometry {
            width: self.width,
            height: self.height,
            channels: self.channels,
            blocks_x: self.width.div_ceil(self.step),
            blocks_y: self.height.div_ceil(self.step),
            step: self.step,
            ring_frames: self.ring_frames,
        }
    }
}

/// Tightly packed motion fields, one slice per neighbour.
pub struct GrainBenchFields<'a> {
    /// Every neighbour's vectors, two `f32` words per block.
    pub mv_field: &'a GpuBuffer,
    /// Every neighbour's confidence, one word per block.
    pub confidence: &'a GpuBuffer,
    /// The neighbours the fields hold.
    pub neighbours: u32,
}

/// The saved vectors ring, one entry per ring frame.
pub struct GrainBenchSaved<'a> {
    /// Each entry's vectors, two `f32` words per block.
    pub saved_mv: &'a GpuBuffer,
    /// Each entry's confidence, one word per block.
    pub saved_conf: &'a GpuBuffer,
}

/// Queues the copy of neighbour `neighbour`'s vectors into saved entry `entry`.
pub fn save_vectors(
    client: &GpuClient,
    plane: &GrainBenchPlane,
    fields: &GrainBenchFields,
    saved: &GrainBenchSaved,
    neighbour: u32,
    entry: u32,
) -> Result<(), GpuError> {
    let geometry = plane.geometry();
    let blocks = geometry.blocks_x * geometry.blocks_y;
    let pass_fields = PassFields {
        mv_field: fields.mv_field,
        confidence: fields.confidence,
        mv_stride: blocks * 2,
        conf_stride: blocks,
        neighbours: fields.neighbours,
    };
    let saved_vectors = SavedVectors {
        saved_mv: saved.saved_mv,
        saved_conf: saved.saved_conf,
    };

    run_grain_save_vectors(client, &geometry, &pass_fields, &saved_vectors, entry, neighbour)
}

/// The buffers a benched measure reads and writes.
pub struct GrainMeasureBuffers<'a> {
    /// The noisy ring.
    pub input: &'a GpuBuffer,
    /// The frame's denoised output.
    pub output: &'a GpuBuffer,
    /// The saved vectors ring.
    pub saved: GrainBenchSaved<'a>,
    /// The std bucket edges.
    pub edges: &'a GpuBuffer,
    /// Each cell's partial.
    pub partials: &'a GpuBuffer,
    /// The chunk's grouped records.
    pub chunk: &'a GpuBuffer,
}

/// Queues the measure of ring slot 0 against slot 1, on channel 1 without the luma band when
/// `chroma`.
pub fn measure(
    client: &GpuClient,
    plane: &GrainBenchPlane,
    chroma: bool,
    buffers: &GrainMeasureBuffers,
) -> Result<(), GpuError> {
    let geometry = plane.geometry();
    let frame = GrainFrame {
        input: buffers.input,
        output: buffers.output,
        frame_slot: 0,
        next_or_own_slot: 1,
        has_source: true,
    };
    let table_plan = TablePlan {
        channel: u32::from(chroma),
        luma_band: !chroma,
        sigma_hint: 0.0,
    };
    let table_buffers = TableBuffers {
        saved: SavedVectors {
            saved_mv: buffers.saved.saved_mv,
            saved_conf: buffers.saved.saved_conf,
        },
        edges: buffers.edges,
        partials: buffers.partials,
        autocov: buffers.chunk,
    };

    run_grain_measure(client, &geometry, &frame, &table_plan, &table_buffers)
}

/// The frame a benched projection reads.
pub struct GrainBenchFrame<'a> {
    /// The noisy ring.
    pub input: &'a GpuBuffer,
    /// The frame's denoised output.
    pub output: &'a GpuBuffer,
}

/// Queues the projection of ring slot 0 into history slot `history_slot`, on channel 1 without the
/// luma band when `chroma`.
pub fn project(
    client: &GpuClient,
    plane: &GrainBenchPlane,
    chroma: bool,
    frame: &GrainBenchFrame,
    patterns: &GpuBuffer,
    history: &GpuBuffer,
    history_slot: u32,
) -> Result<(), GpuError> {
    let geometry = plane.geometry();
    let project_frame = ProjectFrame {
        input: frame.input,
        output: frame.output,
        frame_slot: 0,
    };
    let persist_plan = PersistPlan {
        channel: u32::from(chroma),
        lags: 0,
        luma_band: !chroma,
        record_offset: 0,
        sigma_hint: 0.0,
    };

    run_grain_project(
        client,
        &geometry,
        &project_frame,
        &persist_plan,
        patterns,
        history,
        history_slot,
    )
}

/// The plane a benched IIR stabiliser kernel runs on.
#[derive(Debug, Clone, Copy)]
pub struct StabiliseBenchPlane {
    /// The plane width in pixels.
    pub width: u32,
    /// The plane height in pixels.
    pub height: u32,
    /// Interleaved samples per pixel.
    pub channels: u32,
    /// Fine motion grid columns.
    pub blocks_x: u32,
    /// Fine motion grid rows.
    pub blocks_y: u32,
}

/// The buffers a benched IIR stabiliser kernel reads and writes.
pub struct StabiliseBenchBuffers<'a> {
    /// Current denoised plane.
    pub denoised: &'a GpuBuffer,
    /// Previous stabilised history plane.
    pub history: &'a GpuBuffer,
    /// Direct 1-step backward flow field.
    pub backward_flow: &'a GpuBuffer,
    /// Forward-backward confidence plane.
    pub confidence: &'a GpuBuffer,
    /// Single-word pair flags buffer.
    pub pair_flags: &'a GpuBuffer,
    /// Stabilised output plane.
    pub output: &'a GpuBuffer,
}

/// Dispatches the single-pass IIR temporal stabiliser kernel for benchmarking.
pub fn stabilise_iir(
    client: &GpuClient,
    plane: &StabiliseBenchPlane,
    strength: StabilizeStrength,
    buffers: &StabiliseBenchBuffers<'_>,
) -> Result<(), GpuError> {
    let geom = StabiliseIirGeometry {
        width: plane.width,
        height: plane.height,
        channels: plane.channels,
        blocks_x: plane.blocks_x,
        blocks_y: plane.blocks_y,
    };
    let preset = strength.preset();
    let bindings = StabiliseIirBindings {
        denoised: buffers.denoised.whole(),
        history: buffers.history.whole(),
        backward_flow: buffers.backward_flow.whole(),
        confidence: buffers.confidence.whole(),
        pair_flags: buffers.pair_flags.whole(),
        output: buffers.output.whole(),
    };

    launch_stabilise_iir(client, &geom, preset, 6.0 / 255.0, true, bindings)
}
