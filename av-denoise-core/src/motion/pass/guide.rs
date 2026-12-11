use super::params::COARSE_SCALE;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::params::LevelSpec;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::{
    PASS_DOWNSAMPLE,
    PASS_GUIDE_COLS_R3,
    PASS_GUIDE_COLS_R5,
    PASS_GUIDE_COLS_R6,
    PASS_GUIDE_ROWS_R3,
    PASS_GUIDE_ROWS_R5,
    PASS_GUIDE_ROWS_R6,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::{IMAGE_TILE, image_groups};

/// Units along each axis of one cube of the guide kernels.
pub const GUIDE_UNITS: u32 = 16;

/// How far the Gaussian taps reach, in multiples of the blur.
const TAP_REACH: f32 = 3.0;

#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(COARSE_SCALE == 4, "pass_downsample averages 4 by 4 squares");
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    IMAGE_TILE == GUIDE_UNITS,
    "the guide kernels run on the guide tile size"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    runs_on_tile(&PASS_GUIDE_ROWS_R6) && runs_on_tile(&PASS_GUIDE_COLS_R6),
    "the radius 6 guide blurs run one thread per pixel of a square tile"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    runs_on_tile(&PASS_GUIDE_ROWS_R5) && runs_on_tile(&PASS_GUIDE_COLS_R5),
    "the radius 5 guide blurs run one thread per pixel of a square tile"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    runs_on_tile(&PASS_GUIDE_ROWS_R3) && runs_on_tile(&PASS_GUIDE_COLS_R3),
    "the radius 3 guide blurs run one thread per pixel of a square tile"
);
#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = assert!(
    runs_on_tile(&PASS_DOWNSAMPLE),
    "pass_downsample runs one thread per coarse sample of a square tile"
);

#[cfg(any(feature = "vulkan", feature = "metal"))]
const fn runs_on_tile(entry: &KernelEntry) -> bool {
    entry.workgroup[0] == IMAGE_TILE && entry.workgroup[1] == IMAGE_TILE
}

/// The normalised Gaussian taps of `blur`, reaching three blurs either side.
pub(crate) fn gaussian_weights(blur: f32) -> Vec<f32> {
    let reach = blur * TAP_REACH;
    let radius = reach.ceil() as i32;
    let spread = 2.0 * f64::from(blur) * f64::from(blur);

    let raw: Vec<f64> = (-radius..=radius)
        .map(|offset| {
            let distance = f64::from(offset);
            (-distance * distance / spread).exp()
        })
        .collect();
    let total: f64 = raw.iter().sum();

    raw.iter().map(|weight| (weight / total) as f32).collect()
}

/// The size of the coarse guide of a `width` by `height` frame.
pub(crate) fn coarse_dims(width: u32, height: u32) -> (u32, u32) {
    let coarse_width = width.div_ceil(COARSE_SCALE);
    let coarse_height = height.div_ceil(COARSE_SCALE);

    (coarse_width, coarse_height)
}

/// The row and column blur entries sized for one tap radius.
#[cfg(any(feature = "vulkan", feature = "metal"))]
struct GuideEntries {
    /// The row blur.
    rows: &'static KernelEntry,
    /// The column blur.
    cols: &'static KernelEntry,
}

/// The blur entries for `radius`, which production sizes at 6, 5 and 3.
#[cfg(any(feature = "vulkan", feature = "metal"))]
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
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub struct LevelGuide {
    /// The blurs sized for the level's tap radius.
    entries: GuideEntries,
    /// The normalised Gaussian taps, one per tap.
    weights: GpuBuffer,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl LevelGuide {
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
#[cfg(any(feature = "vulkan", feature = "metal"))]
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
