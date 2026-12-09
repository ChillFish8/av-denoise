use super::cells::cell_readings_len;
use super::fit::{CHROMA_RANGE, LUMA_KNOTS};
use super::kernels::{COEFF_WORDS, COLOUR_UNITS, PREDICT_UNITS};
use crate::collab::geometry::{CELL_SIZE, cell_map_len};
use crate::gpu::shader_index::{SCENE_CELL_COLOUR, SCENE_MAP_PREDICT};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch};
use crate::noise::colour::COLOUR_MEAN_FIELDS;
use crate::noise::gpu::FrameGeometry;
use crate::noise::temporal_stats_blocks;

/// The bytes of one `f32` word.
const WORD_BYTES: u64 = size_of::<f32>() as u64;

/// The distance between the last two luma knots.
const TOP_SPAN: f32 = (LUMA_KNOTS[4] - LUMA_KNOTS[3]) as f32;

const _: () = assert!(
    SCENE_CELL_COLOUR.workgroup[0] == COLOUR_UNITS,
    "scene_cell_colour runs COLOUR_UNITS threads per workgroup"
);
const _: () = assert!(
    SCENE_MAP_PREDICT.workgroup[0] == PREDICT_UNITS,
    "scene_map_predict runs PREDICT_UNITS threads per workgroup"
);

/// Writes the Cb and Cr of every cell in `readings` from `means`, the luma grid's block means of the
/// same frame.
///
/// A frame with no cells queues nothing.
pub fn run_cell_colour(
    client: &GpuClient,
    means: &GpuBuffer,
    readings: &GpuBuffer,
    frame: FrameGeometry,
) -> Result<(), GpuError> {
    let cells_x = frame.width.div_ceil(CELL_SIZE);
    let cells_y = frame.height.div_ceil(CELL_SIZE);
    let cells = cells_x * cells_y;
    if cells == 0 {
        return Ok(());
    }

    let (blocks_x, blocks_y) = temporal_stats_blocks(frame.width, frame.height);
    let means_words = blocks_x * blocks_y * COLOUR_MEAN_FIELDS;
    let means_bytes = u64::from(means_words) * WORD_BYTES;
    let readings_words = cell_readings_len(frame.width, frame.height) as u64;
    let readings_bytes = readings_words * WORD_BYTES;

    let push = [cells_x, cells_y, blocks_x];
    let bindings = [means.range(0, means_bytes), readings.range(0, readings_bytes)];
    let launch = Launch {
        kernel: &SCENE_CELL_COLOUR,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [cells.div_ceil(COLOUR_UNITS), 1, 1],
    };
    client.dispatch(&launch)
}

/// Predicts the map of a frame from its cell `readings` into `map`.
///
/// `coefficients` holds [coefficient_words](crate::noise::scene::map::coefficient_words) of the
/// fit. Each cell gets its predicted level as a standard deviation in 8-bit codes. A frame with no
/// cells queues nothing.
pub fn run_map_predict(
    client: &GpuClient,
    readings: &GpuBuffer,
    coefficients: &GpuBuffer,
    map: &GpuBuffer,
    frame: FrameGeometry,
) -> Result<(), GpuError> {
    let cells = cell_map_len(frame.width, frame.height) as u32;
    if cells == 0 {
        return Ok(());
    }

    let readings_words = cell_readings_len(frame.width, frame.height) as u64;
    let readings_bytes = readings_words * WORD_BYTES;
    let coefficients_bytes = u64::from(COEFF_WORDS) * WORD_BYTES;
    let map_bytes = u64::from(cells) * WORD_BYTES;

    let spec = [CHROMA_RANGE.to_bits(), TOP_SPAN.to_bits()];
    let push = [cells];
    let bindings = [
        readings.range(0, readings_bytes),
        coefficients.range(0, coefficients_bytes),
        map.range(0, map_bytes),
    ];
    let launch = Launch {
        kernel: &SCENE_MAP_PREDICT,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [cells.div_ceil(PREDICT_UNITS), 1, 1],
    };
    client.dispatch(&launch)
}
