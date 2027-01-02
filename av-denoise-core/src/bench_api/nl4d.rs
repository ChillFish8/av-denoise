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
use crate::nl4d::stabilise::kernels::{
    StabiliseBindings,
    StabiliseBlendBindings,
    StabiliseGeometry,
    StabiliseWeightsBindings,
    launch_stabilise,
    launch_stabilise_blend,
    launch_stabilise_weights,
};
use crate::nl4d::wiener::kernels::{
    WienerBindings,
    WienerFilterBindings,
    WienerGeometry,
    WienerOverlapBindings,
    launch_wiener,
    launch_wiener_filter,
    launch_wiener_overlap,
};
use crate::nl4d::{StabilizeSmoothing, StabilizeStrength, WienerStrength};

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

/// The plane a benched temporal stabiliser kernel runs on.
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
    /// Symmetric temporal radius (`neighbours = 2 * temporal_radius`, `ring_frames = 2 * temporal_radius + 1`).
    pub temporal_radius: u32,
}

impl StabiliseBenchPlane {
    fn geometry(&self) -> StabiliseGeometry {
        let blocks = self.blocks_x * self.blocks_y;
        StabiliseGeometry {
            width: self.width,
            height: self.height,
            channels: self.channels,
            blocks_x: self.blocks_x,
            blocks_y: self.blocks_y,
            neighbours: 2 * self.temporal_radius,
            mv_stride: blocks * 2,
            conf_stride: blocks,
            ring_frames: 2 * self.temporal_radius + 1,
        }
    }
}

/// The buffers a benched temporal stabiliser kernel reads and writes.
pub struct StabiliseBenchBuffers<'a> {
    /// Denoised frame ring holding `2 * temporal_radius + 1` frames.
    pub frames: &'a GpuBuffer,
    /// Tightly packed sub-pixel motion fields (`2 * temporal_radius` neighbours).
    pub subpixel_mv: &'a GpuBuffer,
    /// Tightly packed forward-backward confidence planes (`2 * temporal_radius` neighbours).
    pub confidence: &'a GpuBuffer,
    /// Ring slot indices for each neighbour (`2 * temporal_radius` entries).
    pub neighbour_slots: &'a [u32],
    /// Normalized block weights written by Pass 1 and read by Pass 2.
    pub block_weights: &'a GpuBuffer,
    /// Stabilised output plane.
    pub output: &'a GpuBuffer,
}

/// Dispatches Pass 1 (`nl4d_stabilise_weights`) for benchmarking.
pub fn stabilise_weights(
    client: &GpuClient,
    plane: &StabiliseBenchPlane,
    strength: StabilizeStrength,
    smoothing: StabilizeSmoothing,
    buffers: &StabiliseBenchBuffers<'_>,
) -> Result<(), GpuError> {
    let geom = plane.geometry();
    let preset = strength.preset();
    let bindings = StabiliseWeightsBindings {
        frames: buffers.frames.whole(),
        subpixel_mv: buffers.subpixel_mv.whole(),
        confidence: buffers.confidence.whole(),
        block_weights: buffers.block_weights.whole(),
    };

    launch_stabilise_weights(
        client,
        &geom,
        preset,
        smoothing,
        0.0,
        plane.temporal_radius,
        buffers.neighbour_slots,
        bindings,
    )
}

/// Dispatches Pass 2 (`nl4d_stabilise_blend`) for benchmarking.
pub fn stabilise_blend(
    client: &GpuClient,
    plane: &StabiliseBenchPlane,
    buffers: &StabiliseBenchBuffers<'_>,
) -> Result<(), GpuError> {
    let geom = plane.geometry();
    let bindings = StabiliseBlendBindings {
        frames: buffers.frames.whole(),
        subpixel_mv: buffers.subpixel_mv.whole(),
        block_weights: buffers.block_weights.whole(),
        output: buffers.output.whole(),
    };

    launch_stabilise_blend(
        client,
        &geom,
        plane.temporal_radius,
        buffers.neighbour_slots,
        bindings,
    )
}

/// Dispatches both MDegrain temporal stabiliser passes (`weights` + `blend`) for benchmarking.
pub fn stabilise(
    client: &GpuClient,
    plane: &StabiliseBenchPlane,
    strength: StabilizeStrength,
    smoothing: StabilizeSmoothing,
    buffers: &StabiliseBenchBuffers<'_>,
) -> Result<(), GpuError> {
    let geom = plane.geometry();
    let preset = strength.preset();
    let bindings = StabiliseBindings {
        frames: buffers.frames.whole(),
        subpixel_mv: buffers.subpixel_mv.whole(),
        confidence: buffers.confidence.whole(),
        block_weights: buffers.block_weights.whole(),
        output: buffers.output.whole(),
    };

    launch_stabilise(
        client,
        &geom,
        preset,
        smoothing,
        0.0,
        plane.temporal_radius,
        buffers.neighbour_slots,
        bindings,
    )
}

/// The plane a benched frequency-domain Wiener kernel runs on.
#[derive(Debug, Clone, Copy)]
pub struct WienerBenchPlane {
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
    /// Symmetric temporal radius (`neighbours = 2 * temporal_radius`, `ring_frames = 2 * temporal_radius + 1`).
    pub temporal_radius: u32,
}

impl WienerBenchPlane {
    fn geometry(&self) -> WienerGeometry {
        let blocks = self.blocks_x * self.blocks_y;
        WienerGeometry {
            width: self.width,
            height: self.height,
            channels: self.channels,
            blocks_x: self.blocks_x,
            blocks_y: self.blocks_y,
            neighbours: 2 * self.temporal_radius,
            mv_stride: blocks * 2,
            conf_stride: blocks,
            ring_frames: 2 * self.temporal_radius + 1,
        }
    }
}

/// The buffers a benched frequency-domain Wiener kernel reads and writes.
pub struct WienerBenchBuffers<'a> {
    /// Denoised frame ring holding `2 * temporal_radius + 1` frames.
    pub frames: &'a GpuBuffer,
    /// Tightly packed sub-pixel motion fields (`2 * temporal_radius` neighbours).
    pub subpixel_mv: &'a GpuBuffer,
    /// Tightly packed forward-backward confidence planes (`2 * temporal_radius` neighbours).
    pub confidence: &'a GpuBuffer,
    /// Ring slot indices for each neighbour (`2 * temporal_radius` entries).
    pub neighbour_slots: &'a [u32],
    /// Per-block Wiener deltas written by Pass 1 and read by Pass 2.
    pub filtered_blocks: &'a GpuBuffer,
    /// Wiener-filtered output plane.
    pub output: &'a GpuBuffer,
}

/// Dispatches Pass 1 (`nl4d_wiener_filter`) for benchmarking.
pub fn wiener_filter(
    client: &GpuClient,
    plane: &WienerBenchPlane,
    strength: WienerStrength,
    buffers: &WienerBenchBuffers<'_>,
) -> Result<(), GpuError> {
    let geom = plane.geometry();
    let preset = strength.preset();
    let bindings = WienerFilterBindings {
        frames: buffers.frames.whole(),
        subpixel_mv: buffers.subpixel_mv.whole(),
        confidence: buffers.confidence.whole(),
        filtered_blocks: buffers.filtered_blocks.whole(),
    };

    launch_wiener_filter(
        client,
        &geom,
        preset,
        plane.temporal_radius,
        buffers.neighbour_slots,
        bindings,
    )
}

/// Dispatches Pass 2 (`nl4d_wiener_overlap`) for benchmarking.
pub fn wiener_overlap(
    client: &GpuClient,
    plane: &WienerBenchPlane,
    buffers: &WienerBenchBuffers<'_>,
) -> Result<(), GpuError> {
    let geom = plane.geometry();
    let has_active = buffers
        .neighbour_slots
        .iter()
        .take(geom.neighbours as usize)
        .any(|&slot| slot != u32::MAX);
    let bindings = WienerOverlapBindings {
        frames: buffers.frames.whole(),
        filtered_blocks: buffers.filtered_blocks.whole(),
        output: buffers.output.whole(),
    };

    launch_wiener_overlap(client, &geom, plane.temporal_radius, has_active, bindings)
}

/// Dispatches both frequency-domain Wiener passes (`filter` + `overlap`) for benchmarking.
pub fn wiener(
    client: &GpuClient,
    plane: &WienerBenchPlane,
    strength: WienerStrength,
    buffers: &WienerBenchBuffers<'_>,
) -> Result<(), GpuError> {
    let geom = plane.geometry();
    let preset = strength.preset();
    let bindings = WienerBindings {
        frames: buffers.frames.whole(),
        subpixel_mv: buffers.subpixel_mv.whole(),
        confidence: buffers.confidence.whole(),
        filtered_blocks: buffers.filtered_blocks.whole(),
        output: buffers.output.whole(),
    };

    launch_wiener(
        client,
        &geom,
        preset,
        plane.temporal_radius,
        buffers.neighbour_slots,
        bindings,
    )
}
