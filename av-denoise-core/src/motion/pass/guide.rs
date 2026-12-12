use super::params::COARSE_SCALE;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::params::LevelSpec;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::{
    PASS_DOWNSAMPLE,
    PASS_GUIDE_COLS_ALL,
    PASS_GUIDE_COLS_R3,
    PASS_GUIDE_COLS_R5,
    PASS_GUIDE_COLS_R6,
    PASS_GUIDE_ROWS_ALL,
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
    runs_on_tile(&PASS_GUIDE_ROWS_ALL) && runs_on_tile(&PASS_GUIDE_COLS_ALL),
    "the fused guide blurs run one thread per pixel of a square tile"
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
#[cfg(any(test, feature = "bench-api"))]
struct GuideEntries {
    /// The row blur.
    rows: &'static KernelEntry,
    /// The column blur.
    cols: &'static KernelEntry,
}

/// The blur entries for `radius`, which production sizes at 6, 5 and 3.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg(any(test, feature = "bench-api"))]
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
#[cfg(any(test, feature = "bench-api"))]
pub struct LevelGuide {
    /// The blurs sized for the level's tap radius.
    entries: GuideEntries,
    /// The normalised Gaussian taps, one per tap.
    weights: GpuBuffer,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[cfg(any(test, feature = "bench-api"))]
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

/// The tap radii expected by the fused multi-output guide kernels, coarsest first.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const FUSED_GUIDE_RADII: [u32; 3] = [6, 5, 3];

/// Builds all three motion-pass guide planes (`r=6`, `r=5`, `r=3`) in one fused row pass and
/// one fused column pass.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub struct FusedGuides {
    /// The normalised Gaussian taps of all three levels packed consecutively (`13 + 11 + 7` words).
    weights: GpuBuffer,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl FusedGuides {
    /// Uploads the packed Gaussian taps of `levels` to `client`.
    ///
    /// Refuses levels whose tap radii do not match `[6, 5, 3]`.
    pub(crate) fn new(client: &GpuClient, levels: &[LevelSpec; 3]) -> Result<Self, GpuError> {
        let mut packed = Vec::new();
        for (level, &expected_radius) in levels.iter().zip(&FUSED_GUIDE_RADII) {
            let weights = gaussian_weights(level.blur);
            let radius = (weights.len() / 2) as u32;
            if radius != expected_radius {
                return Err(GpuError::MissingVariant {
                    name: "pass_guide_rows_all",
                    variant: format!("a tap radius of {radius} (expected {expected_radius})"),
                });
            }
            packed.extend_from_slice(&weights);
        }

        let weights = client.upload_read_only(&packed)?;

        Ok(Self { weights })
    }

    /// Queues the fused row and column blurs of the `width` by `height` `plane` into `guides`,
    /// using `scratch` for the three intermediate row-blurred planes.
    pub fn run(
        &self,
        client: &GpuClient,
        plane: &GpuBuffer,
        width: u32,
        height: u32,
        scratch: [&GpuBuffer; 3],
        guides: [&GpuBuffer; 3],
    ) -> Result<(), GpuError> {
        self.run_rows(client, plane, width, height, scratch)?;

        self.run_cols(client, scratch, width, height, guides)
    }

    /// Queues the fused row blur of the `width` by `height` `plane` into the three `rows` planes.
    pub fn run_rows(
        &self,
        client: &GpuClient,
        plane: &GpuBuffer,
        width: u32,
        height: u32,
        rows: [&GpuBuffer; 3],
    ) -> Result<(), GpuError> {
        let plane_bytes = u64::from(width) * u64::from(height) * WORD_BYTES;
        let push = [width, height];
        let bindings = [
            plane.range(0, plane_bytes),
            self.weights.whole(),
            rows[0].range(0, plane_bytes),
            rows[1].range(0, plane_bytes),
            rows[2].range(0, plane_bytes),
        ];
        let launch = Launch {
            kernel: &PASS_GUIDE_ROWS_ALL,
            spec: &[],
            push: bytemuck::cast_slice(&push),
            bindings: &bindings,
            groups: image_groups(width, height),
        };

        client.dispatch(&launch)
    }

    /// Queues the fused column blur of the three row-blurred `rows` planes into `guides`.
    pub fn run_cols(
        &self,
        client: &GpuClient,
        rows: [&GpuBuffer; 3],
        width: u32,
        height: u32,
        guides: [&GpuBuffer; 3],
    ) -> Result<(), GpuError> {
        let plane_bytes = u64::from(width) * u64::from(height) * WORD_BYTES;
        let push = [width, height];
        let bindings = [
            rows[0].range(0, plane_bytes),
            rows[1].range(0, plane_bytes),
            rows[2].range(0, plane_bytes),
            self.weights.whole(),
            guides[0].range(0, plane_bytes),
            guides[1].range(0, plane_bytes),
            guides[2].range(0, plane_bytes),
        ];
        let launch = Launch {
            kernel: &PASS_GUIDE_COLS_ALL,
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
