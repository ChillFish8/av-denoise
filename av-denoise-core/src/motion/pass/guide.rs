use super::params::COARSE_SCALE;

/// Units along each axis of one cube of the guide kernels.
pub const GUIDE_UNITS: u32 = 16;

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

/// The size of the coarse guide of a `width` by `height` frame.
pub(crate) fn coarse_dims(width: u32, height: u32) -> (u32, u32) {
    let coarse_width = width.div_ceil(COARSE_SCALE);
    let coarse_height = height.div_ceil(COARSE_SCALE);

    (coarse_width, coarse_height)
}
