use crate::gpu::shader_index::COLOUR_GAIN_PROBE;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch};
use crate::noise::colour::{COLOUR_CELL_WORDS, COLOUR_CELLS};
use crate::noise::gpu::colour::{GpuCellFrame, GpuColourCells};
use crate::noise::gpu::colour_fit::{GpuColourFit, colour_table_spec};
use crate::noise::history::history_capacity;
use crate::noise::tests::colour_fit::{
    FitBlock,
    FitOutputs,
    check_a_field_without_colour_effect_gives_gains_near_one,
    check_a_luma_fit_writes_no_gains,
    check_a_thin_scene_gives_gains_near_one,
    check_chroma_gains_preserve_the_plane_average,
    check_gpu_fit_matches_the_host_reference,
    fit_frame,
    scene_bounds,
    scene_frames,
};
use crate::testing::test_gpu_client;

/// The temporal radius every cell ring here is sized for.
const RING_RADIUS: u32 = 1;

/// The values [COLOUR_GAIN_PROBE] writes per query, the single gain then both gains of the pair.
const PROBE_OUTPUTS: usize = 3;

/// The threads of one [COLOUR_GAIN_PROBE] workgroup.
const PROBE_THREADS: u32 = 64;

/// A scene pooled and fitted on rust-gpu.
struct GpuFitRun {
    /// The client the scene pools and fits on.
    gpu: GpuClient,
    /// The planes of the pass.
    planes: u32,
    /// The cells the scene pools into.
    cells: GpuColourCells,
    /// The model fitted from the window.
    fit: GpuColourFit,
}

impl FitOutputs for GpuFitRun {
    fn window(&self) -> Vec<f32> {
        let window = self.cells.window();
        self.gpu.read(window).expect("the window reads back")
    }

    fn table(&self) -> Vec<f32> {
        let table = self.fit.table();
        self.gpu.read(table).expect("the table reads back")
    }

    fn gains(&self) -> Vec<f32> {
        let gains = self.fit.gains();
        self.gpu.read(gains).expect("the gains read back")
    }

    fn looked_up(&self, plane: u32, queries: &[[f32; 3]]) -> Vec<f32> {
        assert!(plane < self.planes, "plane {plane} is fitted");

        let base = plane * COLOUR_CELLS;
        let looked_up = rust_gpu_lookup(&self.gpu, self.fit.gains(), (base, base), queries);

        looked_up.iter().map(|outputs| outputs[0]).collect()
    }
}

/// The rust-gpu [FitRunner](crate::noise::tests::colour_fit::FitRunner).
fn run_fit_on_rust_gpu(planes: u32, luma: bool, blocks: &[FitBlock]) -> Box<dyn FitOutputs> {
    let gpu = test_gpu_client();
    let capacity = history_capacity(RING_RADIUS);
    let built = GpuColourCells::new(&gpu, planes, luma, capacity);
    let cells = built.expect("the cells allocate");
    let built = GpuColourFit::new(&gpu, planes, luma);
    let fit = built.expect("the fit allocates");

    let frames = scene_frames(blocks);
    for (frame, frame_blocks) in frames.iter().enumerate() {
        let inputs = fit_frame(planes, frame_blocks);
        let records = gpu.upload(&inputs.records).expect("upload the records");
        let means = gpu.upload(&inputs.means).expect("upload the means");
        let input = GpuCellFrame {
            records: records.whole(),
            means: &means,
            width: inputs.width,
            height: inputs.height,
            grain_scale: inputs.grain_scale,
        };
        let queued = cells.queue_frame(&gpu, &input, frame as u32);
        queued.expect("the frame pools");
    }

    let bounds = scene_bounds(&frames);
    let queued = cells.queue_window(&gpu, bounds);
    queued.expect("the window queues");

    let queued = fit.queue(&gpu, cells.window());
    queued.expect("the fit queues");

    let run = GpuFitRun {
        gpu,
        planes,
        cells,
        fit,
    };
    Box::new(run)
}

/// The rust-gpu lookup of the log gain tables that start at the words `bases` names in `table`, at
/// every query colour.
///
/// Each query gives the single gain of the first table, then the pair of gains of both tables.
fn rust_gpu_lookup(
    gpu: &GpuClient,
    table: &GpuBuffer,
    bases: (u32, u32),
    queries: &[[f32; 3]],
) -> Vec<[f32; PROBE_OUTPUTS]> {
    let flat: Vec<f32> = queries.iter().flatten().copied().collect();
    let query_buffer = gpu.upload(&flat).expect("upload the queries");
    let count = queries.len() as u32;
    let output_bytes = (queries.len() * PROBE_OUTPUTS * size_of::<f32>()) as u64;
    let output = gpu.alloc(output_bytes).expect("allocate the gains");

    let (first_base, second_base) = bases;
    let spec = colour_table_spec();
    let push = [first_base, second_base, count];
    let bindings = [table.whole(), query_buffer.whole(), output.whole()];
    let groups = count.div_ceil(PROBE_THREADS);
    let launch = Launch {
        kernel: &COLOUR_GAIN_PROBE,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [groups, 1, 1],
    };
    gpu.dispatch(&launch).expect("the probe dispatches");

    let gains: Vec<f32> = gpu.read(&output).expect("the looked up gains read back");
    let (outputs, _) = gains.as_chunks::<PROBE_OUTPUTS>();

    outputs.to_vec()
}

#[test]
fn gpu_fit_matches_the_host_reference_on_rust_gpu() {
    check_gpu_fit_matches_the_host_reference(run_fit_on_rust_gpu);
}

#[test]
fn a_luma_fit_writes_no_gains_on_rust_gpu() {
    check_a_luma_fit_writes_no_gains(run_fit_on_rust_gpu);
}

#[test]
fn a_field_without_colour_effect_gives_gains_near_one_on_rust_gpu() {
    check_a_field_without_colour_effect_gives_gains_near_one(run_fit_on_rust_gpu);
}

#[test]
fn a_thin_scene_gives_gains_near_one_on_rust_gpu() {
    check_a_thin_scene_gives_gains_near_one(run_fit_on_rust_gpu);
}

#[test]
fn chroma_gains_preserve_the_plane_average_on_rust_gpu() {
    check_chroma_gains_preserve_the_plane_average(run_fit_on_rust_gpu);
}

#[test]
fn three_fit_planes_are_refused() {
    let gpu = test_gpu_client();

    let refused = GpuColourFit::new(&gpu, 3, false);
    assert!(
        matches!(refused, Err(GpuError::ChannelCount { channels: 3, .. })),
        "three planes gave {:?}",
        refused.err()
    );
}

#[test]
fn a_short_fit_window_is_refused() {
    let gpu = test_gpu_client();
    let built = GpuColourFit::new(&gpu, 2, false);
    let fit = built.expect("the fit allocates");

    // A chroma window also holds a plane record per plane, past every plane's cells.
    let cell_words = (2 * COLOUR_CELLS * COLOUR_CELL_WORDS) as usize;
    let cells_only = vec![0.0_f32; cell_words];
    let short = gpu.upload(&cells_only).expect("upload the window");

    let refused = fit.queue(&gpu, &short);
    let mismatch = matches!(
        &refused,
        Err(GpuError::LaunchMismatch {
            what: "window bytes",
            ..
        })
    );
    assert!(mismatch, "a short window gave {refused:?}");
}
