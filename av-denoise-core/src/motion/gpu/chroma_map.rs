use crate::gpu::shader_index::{
    MC_MAP_LUMA_CONFIDENCE_YUV420,
    MC_MAP_LUMA_CONFIDENCE_YUV422,
    MC_MAP_LUMA_CONFIDENCE_YUV444,
    MC_MAP_LUMA_FIELDS_YUV420,
    MC_MAP_LUMA_FIELDS_YUV422,
    MC_MAP_LUMA_FIELDS_YUV444,
};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES};
use crate::motion::chroma_map::{FieldLayout, MAP_THREADS, Subsampling, covers};

const _: () = assert!(
    runs_on_map_tile(&MC_MAP_LUMA_FIELDS_YUV444)
        && runs_on_map_tile(&MC_MAP_LUMA_FIELDS_YUV422)
        && runs_on_map_tile(&MC_MAP_LUMA_FIELDS_YUV420),
    "the field maps run one thread per chroma block of the CubeCL tile"
);
const _: () = assert!(
    runs_on_map_tile(&MC_MAP_LUMA_CONFIDENCE_YUV444)
        && runs_on_map_tile(&MC_MAP_LUMA_CONFIDENCE_YUV422)
        && runs_on_map_tile(&MC_MAP_LUMA_CONFIDENCE_YUV420),
    "the confidence maps run one thread per chroma block of the CubeCL tile"
);

const fn runs_on_map_tile(entry: &KernelEntry) -> bool {
    entry.workgroup[0] == MAP_THREADS && entry.workgroup[1] == MAP_THREADS
}

/// The field and confidence map entries sized for one chroma layout.
pub(crate) struct ChromaEntries {
    /// The motion field map.
    pub fields: &'static KernelEntry,
    /// The block confidence map.
    pub confidence: &'static KernelEntry,
}

/// The entries for mapping `luma` onto `chroma` at `subsampling`.
///
/// A chroma block covers 1 by 1 luma blocks at 4:4:4, 3 by 1 at 4:2:2 and 3 by 3 at 4:2:0. Any
/// other footprint is refused.
pub(crate) fn chroma_entries(
    luma: FieldLayout,
    chroma: FieldLayout,
    subsampling: Subsampling,
) -> Result<ChromaEntries, GpuError> {
    let (covers_x, covers_y) = covers(luma, chroma, subsampling);
    let shift_x = subsampling.shift_x;
    let shift_y = subsampling.shift_y;

    let (fields, confidence) = match (covers_x, covers_y, shift_x, shift_y) {
        (1, 1, 0, 0) => (&MC_MAP_LUMA_FIELDS_YUV444, &MC_MAP_LUMA_CONFIDENCE_YUV444),
        (3, 1, 1, 0) => (&MC_MAP_LUMA_FIELDS_YUV422, &MC_MAP_LUMA_CONFIDENCE_YUV422),
        (3, 3, 1, 1) => (&MC_MAP_LUMA_FIELDS_YUV420, &MC_MAP_LUMA_CONFIDENCE_YUV420),
        _ => {
            let footprint = format!("{covers_x} by {covers_y} luma blocks");
            let variant = format!("{footprint} at shifts {shift_x} and {shift_y}");
            return Err(GpuError::MissingVariant {
                name: "mc_map_luma",
                variant,
            });
        },
    };

    Ok(ChromaEntries { fields, confidence })
}

/// The spec constants both maps take, the luma grid then the chroma grid.
fn grid_spec(luma: FieldLayout, luma_stride: u32, chroma: FieldLayout, chroma_stride: u32) -> [u32; 8] {
    [
        luma.blocks_x,
        luma.blocks_y,
        luma.step,
        luma_stride,
        chroma.blocks_x,
        chroma.blocks_y,
        chroma.step,
        chroma_stride,
    ]
}

/// The workgroups that cover the chroma grid once per field.
fn map_groups(chroma: FieldLayout, fields: u32) -> [u32; 3] {
    let groups_x = chroma.blocks_x.div_ceil(MAP_THREADS);
    let groups_y = chroma.blocks_y.div_ceil(MAP_THREADS);

    [groups_x, groups_y, fields]
}

/// Queues the map of `fields` luma motion fields onto the chroma block grid.
pub(crate) fn map_luma_fields(
    client: &GpuClient,
    luma_field: &GpuBuffer,
    luma: FieldLayout,
    chroma_field: &GpuBuffer,
    chroma: FieldLayout,
    subsampling: Subsampling,
    fields: u32,
) -> Result<(), GpuError> {
    let entries = chroma_entries(luma, chroma, subsampling)?;
    let luma_bytes = u64::from(fields) * u64::from(luma.stride) * WORD_BYTES;
    let chroma_bytes = u64::from(fields) * u64::from(chroma.stride) * WORD_BYTES;

    let spec = grid_spec(luma, luma.stride, chroma, chroma.stride);
    let bindings = [
        luma_field.range(0, luma_bytes),
        chroma_field.range(0, chroma_bytes),
    ];
    let launch = Launch {
        kernel: entries.fields,
        spec: &spec,
        push: &[],
        bindings: &bindings,
        groups: map_groups(chroma, fields),
    };

    client.dispatch(&launch)
}

/// The confidence planes one side of [map_luma_confidence] reads or writes.
pub(crate) struct GpuConfidencePlanes<'a> {
    /// One `f32` confidence per block, plane after plane.
    pub planes: &'a GpuBuffer,
    /// The block grid of each plane.
    pub layout: FieldLayout,
    /// `f32` values between two neighbours' planes.
    pub stride: u32,
}

/// Queues the map of `fields` planes of luma block confidence onto the chroma block grid.
pub(crate) fn map_luma_confidence(
    client: &GpuClient,
    luma: GpuConfidencePlanes,
    chroma: GpuConfidencePlanes,
    subsampling: Subsampling,
    fields: u32,
) -> Result<(), GpuError> {
    let entries = chroma_entries(luma.layout, chroma.layout, subsampling)?;
    let luma_bytes = u64::from(fields) * u64::from(luma.stride) * WORD_BYTES;
    let chroma_bytes = u64::from(fields) * u64::from(chroma.stride) * WORD_BYTES;

    let spec = grid_spec(luma.layout, luma.stride, chroma.layout, chroma.stride);
    let bindings = [
        luma.planes.range(0, luma_bytes),
        chroma.planes.range(0, chroma_bytes),
    ];
    let launch = Launch {
        kernel: entries.confidence,
        spec: &spec,
        push: &[],
        bindings: &bindings,
        groups: map_groups(chroma.layout, fields),
    };

    client.dispatch(&launch)
}
