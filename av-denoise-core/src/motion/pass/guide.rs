use cubecl::prelude::*;
use cubecl::server::Handle;

use super::kernels::{pass_guide_cols, pass_guide_rows};
use super::params::LevelSpec;

/// How far the Gaussian taps reach, in multiples of the blur.
const TAP_REACH: f32 = 3.0;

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

/// Builds the guide plane one level searches, the frame blurred by the level's Gaussian.
#[derive(Clone)]
pub(crate) struct LevelGuide {
    radius: u32,
    taps: usize,
    weights: Handle,
}

impl LevelGuide {
    pub(crate) fn new(client: &Client, level: &LevelSpec) -> Self {
        let weights = gaussian_weights(level.blur);
        let taps = weights.len();
        let radius = (taps / 2) as u32;
        let weight_bytes = f32::as_bytes(&weights);
        let handle = client.create_from_slice(weight_bytes);

        Self {
            radius,
            taps,
            weights: handle,
        }
    }

    /// Writes the guide of the `width` by `height` `plane` to `guide`, using `scratch` between
    /// the row and column passes.
    ///
    /// `scratch` and `guide` each hold a whole plane.
    pub(crate) fn run(
        &self,
        client: &Client,
        plane: &Handle,
        width: u32,
        height: u32,
        scratch: &Handle,
        guide: &Handle,
    ) {
        let block_x = 16u32;
        let block_y = 16u32;
        let plane_len = (width * height) as usize;
        let dim = CubeDim::new_2d(block_x, block_y);
        let cubes_x = width.div_ceil(block_x);
        let cubes_y = height.div_ceil(block_y);

        unsafe {
            let plane_arg = BufferArg::from_raw_parts(plane.clone(), plane_len);
            let weights_arg = BufferArg::from_raw_parts(self.weights.clone(), self.taps);
            let scratch_arg = BufferArg::from_raw_parts(scratch.clone(), plane_len);
            let grid = CubeCount::new_2d(cubes_x, cubes_y);

            pass_guide_rows::launch_unchecked(
                client,
                grid,
                dim,
                plane_arg,
                weights_arg,
                scratch_arg,
                width,
                height,
                self.radius,
            );
        }

        unsafe {
            let scratch_arg = BufferArg::from_raw_parts(scratch.clone(), plane_len);
            let weights_arg = BufferArg::from_raw_parts(self.weights.clone(), self.taps);
            let guide_arg = BufferArg::from_raw_parts(guide.clone(), plane_len);
            let grid = CubeCount::new_2d(cubes_x, cubes_y);

            pass_guide_cols::launch_unchecked(
                client,
                grid,
                dim,
                scratch_arg,
                weights_arg,
                guide_arg,
                width,
                height,
                self.radius,
            );
        }
    }
}
