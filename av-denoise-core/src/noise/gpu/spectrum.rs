use super::select::GpuSelectBatch;
use super::{FrameGeometry, check_bytes};
use crate::gpu::shader_index::{NOISE_SPECTRUM_CELLS, NOISE_SPECTRUM_FINISH_256, NOISE_SPECTRUM_FINISH_1024};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, KernelEntry, Launch};
use crate::noise::kernels::{
    SPECTRUM_CELL_WORDS,
    SPECTRUM_CUBE_CELLS,
    SPECTRUM_CUBE_THREADS,
    spectrum_cells,
};
use crate::noise::reading::{READING_WORDS, SPECTRUM_QUERIES, SPECTRUM_QUERY, SPECTRUM_TAGS};
use crate::noise::state::frame_spectrum_lanes;

/// The bytes of one `f32` word.
const WORD_BYTES: u64 = size_of::<f32>() as u64;

/// The family name of the finish entries, used when no entry fits a workgroup size.
const FINISH_NAME: &str = "noise_spectrum_finish";

/// Every finish entry, one per workgroup size production resolves with.
const FINISH_VARIANTS: [&KernelEntry; 2] = [&NOISE_SPECTRUM_FINISH_256, &NOISE_SPECTRUM_FINISH_1024];

/// The bindings of each finish entry, which never reads the batch's queries or tag ranges.
const FINISH_BINDINGS: u32 = 4;

const _: () = assert!(
    NOISE_SPECTRUM_CELLS.workgroup[0] == SPECTRUM_CUBE_THREADS,
    "noise_spectrum_cells runs eight lanes per cell of its workgroup"
);
const _: () = {
    let mut index = 0;
    while index < FINISH_VARIANTS.len() {
        assert!(
            FINISH_VARIANTS[index].bindings == FINISH_BINDINGS,
            "noise_spectrum_finish never reads queries or tag ranges"
        );
        index += 1;
    }
};

/// A spectrum batch for `geometry`, as a luma state with the frame spectrum on builds it.
pub fn spectrum_batch(client: &GpuClient, geometry: FrameGeometry) -> Result<GpuSelectBatch, GpuError> {
    let lanes = frame_spectrum_lanes(geometry.width, geometry.height);
    let min_counts = [0_u32; SPECTRUM_TAGS as usize];

    GpuSelectBatch::new(client, lanes, &min_counts, &[SPECTRUM_QUERY])
}

/// The bytes of the cell energies [queue_spectrum] writes for `geometry`.
pub fn spectrum_cells_bytes(geometry: FrameGeometry) -> u64 {
    let lanes = frame_spectrum_lanes(geometry.width, geometry.height);
    let words = u64::from(lanes) * u64::from(SPECTRUM_CELL_WORDS);

    words * WORD_BYTES
}

/// The finish entry whose workgroup takes `cube_threads` threads.
pub(crate) fn finish_kernel(cube_threads: u32) -> Result<&'static KernelEntry, GpuError> {
    let matching = FINISH_VARIANTS
        .into_iter()
        .find(|kernel| kernel.workgroup[0] == cube_threads);

    let Some(kernel) = matching else {
        let variant = format!("{cube_threads} threads");
        return Err(GpuError::MissingVariant {
            name: FINISH_NAME,
            variant,
        });
    };

    Ok(kernel)
}

/// Queues the band rms of the flattest quarter of the luma cells of the frame in `slot` of `input`,
/// into the band words of the slot's reading, returning how many launches that took.
///
/// It runs the cell transform, the three passes of `select` and the finish in 5 launches.
/// `input` is a ring of single-channel frames. `cells` holds [spectrum_cells_bytes] bytes, and
/// `select` is a [spectrum_batch] for `geometry`.
/// The finish runs on `cube_threads` threads.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument mirrors one input of the CubeCL launch"
)]
pub fn queue_spectrum(
    client: &GpuClient,
    input: &GpuBuffer,
    cells: BufferRange<'_>,
    readings: BufferRange<'_>,
    select: &GpuSelectBatch,
    geometry: FrameGeometry,
    slot: u32,
    cube_threads: u32,
) -> Result<u32, GpuError> {
    let finish = finish_kernel(cube_threads)?;

    let cell_count = spectrum_cells(geometry.width, geometry.height);
    let lanes = frame_spectrum_lanes(geometry.width, geometry.height);
    check_batch(select, lanes)?;

    let name = NOISE_SPECTRUM_CELLS.name;
    let cells_bytes = spectrum_cells_bytes(geometry);
    check_bytes(name, "cells bytes", cells_bytes, cells)?;

    let readings_words = (u64::from(slot) + 1) * u64::from(READING_WORDS);
    let readings_bytes = readings_words * WORD_BYTES;
    check_bytes(FINISH_NAME, "readings bytes", readings_bytes, readings)?;

    let workgroups = lanes.div_ceil(SPECTRUM_CUBE_CELLS);
    let cells_spec = [geometry.width, geometry.height];
    let push = [slot];
    let cells_bindings = [
        input.whole(),
        cells,
        select.keys().whole(),
        select.tags().whole(),
        select.histogram().whole(),
        select.state().whole(),
    ];
    let cells_launch = Launch {
        kernel: &NOISE_SPECTRUM_CELLS,
        spec: &cells_spec,
        push: bytemuck::cast_slice(&push),
        bindings: &cells_bindings,
        groups: [workgroups, 1, 1],
    };
    client.dispatch(&cells_launch)?;

    let passes = select.queue(client)?;

    let finish_spec = [cell_count];
    let finish_bindings = [
        cells,
        select.histogram().whole(),
        select.state().whole(),
        readings,
    ];
    let finish_launch = Launch {
        kernel: finish,
        spec: &finish_spec,
        push: bytemuck::cast_slice(&push),
        bindings: &finish_bindings,
        groups: [1, 1, 1],
    };
    client.dispatch(&finish_launch)?;

    Ok(passes + 2)
}

/// Fails unless `select` is a spectrum batch of `lanes` lanes.
fn check_batch(select: &GpuSelectBatch, lanes: u32) -> Result<(), GpuError> {
    let shape = BatchShape {
        len: select.len(),
        tag_count: select.tag_count(),
        query_count: select.query_count(),
    };

    check_batch_shape(shape, lanes)
}

/// The size of a select batch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BatchShape {
    /// The elements in the batch.
    pub(crate) len: u32,
    /// The tags elements may carry.
    pub(crate) tag_count: u32,
    /// The queries the batch answers.
    pub(crate) query_count: u32,
}

/// Fails unless `shape` is the shape of a spectrum batch of `lanes` lanes.
pub(crate) fn check_batch_shape(shape: BatchShape, lanes: u32) -> Result<(), GpuError> {
    let name = NOISE_SPECTRUM_CELLS.name;

    if shape.len != lanes {
        return Err(GpuError::LaunchMismatch {
            name,
            what: "spectrum batch lanes",
            expected: lanes as usize,
            got: shape.len as usize,
        });
    }

    if shape.tag_count != SPECTRUM_TAGS {
        return Err(GpuError::LaunchMismatch {
            name,
            what: "spectrum batch tags",
            expected: SPECTRUM_TAGS as usize,
            got: shape.tag_count as usize,
        });
    }

    if shape.query_count != SPECTRUM_QUERIES {
        return Err(GpuError::LaunchMismatch {
            name,
            what: "spectrum batch queries",
            expected: SPECTRUM_QUERIES as usize,
            got: shape.query_count as usize,
        });
    }

    Ok(())
}
