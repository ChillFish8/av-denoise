use crate::gpu::{GpuBuffer, GpuClient, GpuError};
pub use crate::nl4d::gpu::grain::run_grain_reduce_partials;
use crate::nl4d::gpu::grain::{
    GpuGrainFrame,
    GpuPassFields,
    GpuSavedVectors,
    GpuTableBuffers,
    GpuTablePlan,
    run_grain_measure,
    run_grain_save_vectors,
};
use crate::nl4d::gpu::persistence::{GpuPersistPlan, GpuProjectFrame, run_grain_project};
pub use crate::nl4d::gpu::persistence::{persist_blocks, run_grain_persist, run_grain_persist_reduce};
use crate::nl4d::grain::GrainGeometry;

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
    /// Every neighbour's vectors, two `i32` words per block.
    pub mv_field: &'a GpuBuffer,
    /// Every neighbour's confidence, one word per block.
    pub confidence: &'a GpuBuffer,
    /// The neighbours the fields hold.
    pub neighbours: u32,
}

/// The saved vectors ring, one entry per ring frame.
pub struct GrainBenchSaved<'a> {
    /// Each entry's vectors, two `i32` words per block.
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
    let pass_fields = GpuPassFields {
        mv_field: fields.mv_field,
        confidence: fields.confidence,
        mv_stride: blocks * 2,
        conf_stride: blocks,
        neighbours: fields.neighbours,
    };
    let saved_vectors = GpuSavedVectors {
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
    /// The colour block means a chroma measure bins by.
    pub luma_means: Option<&'a GpuBuffer>,
    /// The chunk's histograms.
    pub hist: &'a GpuBuffer,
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
    means_blocks_x: u32,
    buffers: &GrainMeasureBuffers,
    hist_offset: u32,
) -> Result<(), GpuError> {
    let geometry = plane.geometry();
    let frame = GpuGrainFrame {
        input: buffers.input,
        output: buffers.output,
        frame_slot: 0,
        next_or_own_slot: 1,
        has_source: true,
        luma_means: buffers.luma_means,
    };
    let table_plan = GpuTablePlan {
        channel: u32::from(chroma),
        luma_band: !chroma,
        means_blocks_x,
    };
    let table_buffers = GpuTableBuffers {
        saved: GpuSavedVectors {
            saved_mv: buffers.saved.saved_mv,
            saved_conf: buffers.saved.saved_conf,
        },
        edges: buffers.edges,
        partials: buffers.partials,
        hist: buffers.hist,
        autocov: buffers.chunk,
    };

    run_grain_measure(
        client,
        &geometry,
        &frame,
        &table_plan,
        &table_buffers,
        hist_offset,
    )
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
    let project_frame = GpuProjectFrame {
        input: frame.input,
        output: frame.output,
        frame_slot: 0,
    };
    let persist_plan = GpuPersistPlan {
        channel: u32::from(chroma),
        lags: 0,
        luma_band: !chroma,
        record_offset: 0,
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
