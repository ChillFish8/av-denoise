use crate::gpu::shader_index::{
    PASS_DOWNSAMPLE,
    PASS_GUIDE_COLS_R3,
    PASS_GUIDE_COLS_R5,
    PASS_GUIDE_COLS_R6,
    PASS_GUIDE_ROWS_R3,
    PASS_GUIDE_ROWS_R5,
    PASS_GUIDE_ROWS_R6,
};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES};
use crate::motion::gpu::{IMAGE_TILE, image_groups};
use crate::motion::pass::guide::{GUIDE_UNITS, coarse_dims, gaussian_weights};
use crate::motion::pass::params::{COARSE_SCALE, LevelSpec};

const _: () = assert!(COARSE_SCALE == 4, "pass_downsample averages 4 by 4 squares");
const _: () = assert!(
    IMAGE_TILE == GUIDE_UNITS,
    "the guide kernels run the same tile as the CubeCL guides"
);
const _: () = assert!(
    runs_on_tile(&PASS_GUIDE_ROWS_R6) && runs_on_tile(&PASS_GUIDE_COLS_R6),
    "the radius 6 guide blurs run one thread per pixel of a square tile"
);
const _: () = assert!(
    runs_on_tile(&PASS_GUIDE_ROWS_R5) && runs_on_tile(&PASS_GUIDE_COLS_R5),
    "the radius 5 guide blurs run one thread per pixel of a square tile"
);
const _: () = assert!(
    runs_on_tile(&PASS_GUIDE_ROWS_R3) && runs_on_tile(&PASS_GUIDE_COLS_R3),
    "the radius 3 guide blurs run one thread per pixel of a square tile"
);
const _: () = assert!(
    runs_on_tile(&PASS_DOWNSAMPLE),
    "pass_downsample runs one thread per coarse sample of a square tile"
);

const fn runs_on_tile(entry: &KernelEntry) -> bool {
    entry.workgroup[0] == IMAGE_TILE && entry.workgroup[1] == IMAGE_TILE
}

/// The row and column blur entries sized for one tap radius.
struct GuideEntries {
    /// The row blur.
    rows: &'static KernelEntry,
    /// The column blur.
    cols: &'static KernelEntry,
}

/// The blur entries for `radius`, which production sizes at 6, 5 and 3.
fn guide_entries(radius: u32) -> Result<GuideEntries, GpuError> {
    let (rows, cols) = match radius {
        6 => (&PASS_GUIDE_ROWS_R6, &PASS_GUIDE_COLS_R6),
        5 => (&PASS_GUIDE_ROWS_R5, &PASS_GUIDE_COLS_R5),
        3 => (&PASS_GUIDE_ROWS_R3, &PASS_GUIDE_COLS_R3),
        _ => {
            return Err(GpuError::MissingVariant {
                name: "pass_guide_rows",
                variant: format!("a tap radius of {radius}"),
            });
        },
    };

    Ok(GuideEntries { rows, cols })
}

/// Builds the guide plane one level searches, the frame blurred by the level's Gaussian.
pub struct GpuLevelGuide {
    /// The blurs sized for the level's tap radius.
    entries: GuideEntries,
    /// The normalised Gaussian taps, one per tap.
    weights: GpuBuffer,
}

impl GpuLevelGuide {
    /// The guide of `level`, its taps uploaded to `client`.
    ///
    /// A level whose blur reaches a radius with no sized entry is refused.
    pub(crate) fn new(client: &GpuClient, level: &LevelSpec) -> Result<Self, GpuError> {
        let weights = gaussian_weights(level.blur);
        let radius = (weights.len() / 2) as u32;
        let entries = guide_entries(radius)?;
        let weights = client.upload_read_only(&weights)?;

        Ok(Self { entries, weights })
    }

    /// Queues the guide of the `width` by `height` `plane` into `guide`, using `scratch` between
    /// the row and column passes.
    ///
    /// `scratch` and `guide` each hold a whole plane.
    pub fn run(
        &self,
        client: &GpuClient,
        plane: &GpuBuffer,
        width: u32,
        height: u32,
        scratch: &GpuBuffer,
        guide: &GpuBuffer,
    ) -> Result<(), GpuError> {
        self.run_rows(client, plane, width, height, scratch)?;

        self.run_cols(client, scratch, width, height, guide)
    }

    /// Queues the row blur of the `width` by `height` `plane` into `rows`.
    pub fn run_rows(
        &self,
        client: &GpuClient,
        plane: &GpuBuffer,
        width: u32,
        height: u32,
        rows: &GpuBuffer,
    ) -> Result<(), GpuError> {
        self.blur(self.entries.rows, client, plane, width, height, rows)
    }

    /// Queues the column blur of the row blurred `rows` into `guide`.
    pub fn run_cols(
        &self,
        client: &GpuClient,
        rows: &GpuBuffer,
        width: u32,
        height: u32,
        guide: &GpuBuffer,
    ) -> Result<(), GpuError> {
        self.blur(self.entries.cols, client, rows, width, height, guide)
    }

    fn blur(
        &self,
        kernel: &'static KernelEntry,
        client: &GpuClient,
        source: &GpuBuffer,
        width: u32,
        height: u32,
        target: &GpuBuffer,
    ) -> Result<(), GpuError> {
        let plane_bytes = u64::from(width) * u64::from(height) * WORD_BYTES;
        let push = [width, height];
        let bindings = [
            source.range(0, plane_bytes),
            self.weights.whole(),
            target.range(0, plane_bytes),
        ];
        let launch = Launch {
            kernel,
            spec: &[],
            push: bytemuck::cast_slice(&push),
            bindings: &bindings,
            groups: image_groups(width, height),
        };

        client.dispatch(&launch)
    }
}

/// Queues the coarse guide of the `width` by `height` `guide` into `coarse`, each sample the mean
/// of a [COARSE_SCALE] square.
pub fn run_downsample(
    client: &GpuClient,
    guide: &GpuBuffer,
    width: u32,
    height: u32,
    coarse: &GpuBuffer,
) -> Result<(), GpuError> {
    let (coarse_width, coarse_height) = coarse_dims(width, height);
    let plane_bytes = u64::from(width) * u64::from(height) * WORD_BYTES;
    let coarse_bytes = u64::from(coarse_width) * u64::from(coarse_height) * WORD_BYTES;

    let push = [width, height, coarse_width, coarse_height];
    let bindings = [guide.range(0, plane_bytes), coarse.range(0, coarse_bytes)];
    let launch = Launch {
        kernel: &PASS_DOWNSAMPLE,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: image_groups(coarse_width, coarse_height),
    };

    client.dispatch(&launch)
}
