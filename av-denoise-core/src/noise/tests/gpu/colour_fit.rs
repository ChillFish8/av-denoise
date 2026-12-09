use std::f32::consts::PI;

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{assert_same_bits, assert_sum_parity, cubecl_client, read_cubecl};
use crate::gpu::parity::is_bit_exact;
use crate::gpu::shader_index::COLOUR_GAIN_PROBE;
use crate::gpu::{GpuApi, GpuBuffer, GpuClient, GpuError, Launch};
use crate::noise::colour::{
    COLOUR_CELL_WORDS,
    COLOUR_CELLS,
    COLOUR_FIT_CELL_FIELDS,
    COLOUR_FIT_PLANE_WORDS,
    COLOUR_LEVEL_FIELDS,
    ColourFit,
    record_count,
};
use crate::noise::gpu::colour::{GpuCellFrame, GpuColourCells};
use crate::noise::gpu::colour_fit::{GpuColourFit, colour_table_spec};
use crate::noise::history::history_capacity;
use crate::noise::tests::colour_fit::{
    FitBlock,
    FitOutputs,
    cell_scene,
    check_a_field_without_colour_effect_gives_gains_near_one,
    check_a_luma_fit_writes_no_gains,
    check_a_thin_scene_gives_gains_near_one,
    check_chroma_gains_preserve_the_plane_average,
    check_gpu_fit_matches_the_host_reference,
    chroma_reference_scene,
    cubecl_lookup,
    fit_frame,
    luma_reference_scene,
    planted_factor,
    pooled_window,
    scene_bounds,
    scene_frames,
};
use crate::noise::tests::records::hashed_unit;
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

/// Every buffer one fit chain writes, on one backend.
struct FitBuffers {
    /// The ceilings the first fit sets.
    ceilings: Vec<f32>,
    /// The second fit's kept counts and levels.
    levels: Vec<f32>,
    /// The second fit's cell records.
    fit_cells: Vec<f32>,
    /// The second fit's plane headers.
    fit_planes: Vec<f32>,
    /// The second fit's bases at every query.
    bases: Vec<f32>,
    /// The log grain tables.
    table: Vec<f32>,
    /// The log gain tables.
    gains: Vec<f32>,
}

impl FitBuffers {
    /// Every buffer with its name and the words of one of its records, in the order the chain
    /// writes them.
    fn named(&self) -> [(&'static str, &[f32], u32); 7] {
        [
            ("ceilings", &self.ceilings, 1),
            ("levels", &self.levels, COLOUR_LEVEL_FIELDS),
            ("fit cells", &self.fit_cells, COLOUR_FIT_CELL_FIELDS),
            ("fit planes", &self.fit_planes, COLOUR_FIT_PLANE_WORDS),
            ("bases", &self.bases, 1),
            ("table", &self.table, 1),
            ("gains", &self.gains, 1),
        ]
    }
}

/// Compares the records of `expected` and `got`, each `fields` words long, one field at a time.
///
/// Each field takes a Metal tolerance from its own scale. `f32::MAX` marks a cell with no blocks,
/// so those entries must match exactly and stay out of the tolerance.
fn assert_fit_parity(api: GpuApi, label: &str, expected: &[f32], got: &[f32], fields: u32) {
    assert_eq!(expected.len(), got.len(), "{label}: the lengths differ");

    for field in 0..fields as usize {
        let pairs = expected.iter().zip(got).skip(field).step_by(fields as usize);
        let (held, measured): (Vec<_>, Vec<_>) = pairs.partition(|(expected, _)| **expected == f32::MAX);

        let held_expected: Vec<f32> = held.iter().map(|(expected, _)| **expected).collect();
        let held_got: Vec<f32> = held.iter().map(|(_, got)| **got).collect();
        let held_label = format!("{label} field {field} at f32::MAX");
        assert_same_bits(&held_label, &held_expected, &held_got);

        let measured_expected: Vec<f32> = measured.iter().map(|(expected, _)| **expected).collect();
        let measured_got: Vec<f32> = measured.iter().map(|(_, got)| **got).collect();
        let measured_label = format!("{label} field {field}");
        assert_sum_parity(api, &measured_label, &measured_expected, &measured_got);
    }
}

fn cubecl_fit(client: &Client, window: &[f32], planes: u32, luma: bool) -> FitBuffers {
    let window_bytes = f32::as_bytes(window);
    let window_handle = client.create_from_slice(window_bytes);
    let fit = ColourFit::new(client, planes, luma);
    fit.queue(client, &window_handle);

    let read = |handle: &Handle| read_cubecl(client, handle.clone());
    let ceilings = read(fit.ceilings());
    let levels = read(fit.levels());
    let fit_cells = read(fit.fit_cells());
    let fit_planes = read(fit.fit_planes());
    let bases = read(fit.bases());
    let table = read(fit.table());
    let gains = read(fit.gains());

    FitBuffers {
        ceilings,
        levels,
        fit_cells,
        fit_planes,
        bases,
        table,
        gains,
    }
}

fn rust_gpu_fit(gpu: &GpuClient, window: &[f32], planes: u32, luma: bool) -> FitBuffers {
    let window_buffer = gpu.upload(window).expect("upload the window");
    let built = GpuColourFit::new(gpu, planes, luma);
    let fit = built.expect("the fit allocates");
    let queued = fit.queue(gpu, &window_buffer);
    queued.expect("the fit queues");

    let read = |buffer: &GpuBuffer| -> Vec<f32> { gpu.read(buffer).expect("the fit reads back") };
    let ceilings = read(fit.ceilings());
    let levels = read(fit.levels());
    let fit_cells = read(fit.fit_cells());
    let fit_planes = read(fit.fit_planes());
    let bases = read(fit.bases());
    let table = read(fit.table());
    let gains = read(fit.gains());

    FitBuffers {
        ceilings,
        levels,
        fit_cells,
        fit_planes,
        bases,
        table,
        gains,
    }
}

/// One window both backends fit.
struct FitCase {
    /// What the window holds.
    label: &'static str,
    /// The planes of the pass.
    planes: u32,
    /// Whether the pass is the luma pass.
    luma: bool,
    /// The window's decoded sums.
    window: Vec<f32>,
}

impl FitCase {
    fn pooled(label: &'static str, planes: u32, luma: bool, scene: &[FitBlock]) -> Self {
        let window = pooled_window(planes, luma, scene);

        Self {
            label,
            planes,
            luma,
            window,
        }
    }

    /// A window of no blocks at all.
    fn empty(label: &'static str, planes: u32, luma: bool) -> Self {
        let records = record_count(planes, luma);
        let words = (records * COLOUR_CELL_WORDS) as usize;

        Self {
            label,
            planes,
            luma,
            window: vec![0.0; words],
        }
    }
}

/// Windows that fill the whole table, a few brightness bins, too few blocks to populate a cell and
/// nothing at all, for the luma and the chroma pass.
///
/// The pooled windows hold counts and colour sums that are not powers of two, so every divide by
/// them is a true divide.
fn fit_cases() -> Vec<FitCase> {
    let luma_scene = luma_reference_scene();
    let chroma_scene = chroma_reference_scene();
    let planted_scene = cell_scene(220, 5, 2..14, planted_factor);
    let thin_scene = cell_scene(5, 9, 2..14, planted_factor);

    vec![
        FitCase::pooled("luma reference", 1, true, &luma_scene),
        FitCase::pooled("chroma reference", 2, false, &chroma_scene),
        FitCase::pooled("luma planted", 1, true, &planted_scene),
        FitCase::pooled("chroma planted", 2, false, &planted_scene),
        FitCase::pooled("chroma thin", 2, false, &thin_scene),
        FitCase::empty("luma empty", 1, true),
        FitCase::empty("chroma empty", 2, false),
    ]
}

#[test]
fn fit_chain_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();

    for case in fit_cases() {
        let expected = cubecl_fit(&cubecl, &case.window, case.planes, case.luma);
        let got = rust_gpu_fit(&gpu, &case.window, case.planes, case.luma);

        let pairs = expected.named().into_iter().zip(got.named());
        for ((name, expected, fields), (_, got, _)) in pairs {
            let label = format!("{} {name}", case.label);
            assert_fit_parity(api, &label, expected, got, fields);
        }
    }
}

/// Hashed colours across and past the table, then colours on its edges.
///
/// The edges are the darkest and brightest centres, no colour at all, the first and last
/// saturation centres and hues on both sides of the wrap.
fn probe_queries() -> Vec<[f32; 3]> {
    let mut queries: Vec<[f32; 3]> = (0..512u32)
        .map(|index| {
            let luma = 300.0 * hashed_unit(71, index) - 20.0;
            let cb = 160.0 * hashed_unit(72, index) - 80.0;
            let cr = 160.0 * hashed_unit(73, index) - 80.0;
            [luma, cb, cr]
        })
        .collect();

    let hue_edge = PI - 1.0e-3;
    let edges = [
        [8.0, 0.0, 0.0],
        [248.0, 0.0, 0.0],
        [128.0, 0.0, 0.0],
        [128.0, 3.0, 0.0],
        [128.0, 51.0, 0.0],
        [128.0, -20.0, 0.0],
        [128.0, -20.0, -0.0],
        [128.0, 20.0 * hue_edge.cos(), 20.0 * hue_edge.sin()],
        [128.0, 20.0 * hue_edge.cos(), -20.0 * hue_edge.sin()],
    ];
    queries.extend(edges);

    queries
}

#[test]
fn colour_gain_probe_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();

    let table_len = 2 * COLOUR_CELLS;
    let table: Vec<f32> = (0..table_len)
        .map(|index| 2.0 * hashed_unit(61, index) - 1.0)
        .collect();
    let table_bytes = f32::as_bytes(&table);
    let table_handle = cubecl.create_from_slice(table_bytes);
    let table_buffer = gpu.upload(&table).expect("upload the table");
    let queries = probe_queries();

    let expected = [0, COLOUR_CELLS].map(|base| {
        let len = table_len as usize;
        cubecl_lookup(&cubecl, &table_handle, len, base, &queries)
    });
    let got = rust_gpu_lookup(&gpu, &table_buffer, (0, COLOUR_CELLS), &queries);

    let single: Vec<f32> = got.iter().map(|outputs| outputs[0]).collect();
    let first: Vec<f32> = got.iter().map(|outputs| outputs[1]).collect();
    let second: Vec<f32> = got.iter().map(|outputs| outputs[2]).collect();

    assert_sum_parity(api, "single gain", &expected[0], &single);
    assert_sum_parity(api, "first gain of the pair", &expected[0], &first);
    assert_sum_parity(api, "second gain of the pair", &expected[1], &second);

    if is_bit_exact(api) {
        let single_bits: Vec<u32> = single.iter().map(|gain| gain.to_bits()).collect();
        let first_bits: Vec<u32> = first.iter().map(|gain| gain.to_bits()).collect();
        assert_eq!(single_bits, first_bits, "the pair shares the single lookup");
    }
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
