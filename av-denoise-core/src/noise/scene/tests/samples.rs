use crate::noise::scene::fit::CellSample;

/// The 10-bit TV clip limits in 8-bit codes.
pub(super) const LIMITS: (f32, f32) = (16.95, 233.31);

/// How far a sample's luma extremes sit from its mean, in 8-bit codes.
const LUMA_SPREAD: f32 = 2.0;

/// A seeded SplitMix64 stream of uniform and Gaussian values.
pub(super) struct Noise {
    state: u64,
}

impl Noise {
    pub(super) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_bits(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);

        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

        mixed ^ (mixed >> 31)
    }

    /// A value strictly between 0 and 1.
    fn unit(&mut self) -> f64 {
        let bits = self.next_bits() >> 11;
        (bits as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub(super) fn uniform(&mut self, low: f64, high: f64) -> f64 {
        let unit = self.unit();
        low + (high - low) * unit
    }

    /// A standard normal value, by the Box-Muller transform.
    pub(super) fn gaussian(&mut self) -> f64 {
        let radius_unit = self.unit();
        let angle_unit = self.unit();
        let radius = (-2.0 * radius_unit.ln()).sqrt();
        let angle = std::f64::consts::TAU * angle_unit;

        radius * angle.cos()
    }
}

/// A grey cell at `luma` reading `level`, with no texture, motion or lag growth.
pub(super) fn plain_sample(level: f64, luma: f64) -> CellSample {
    let level = level as f32;
    let luma = luma as f32;

    CellSample {
        level,
        spatial_mid: level,
        spatial_fine: level,
        motion: 0.0,
        conf_mean: 1.0,
        luma,
        luma_min: luma - LUMA_SPREAD,
        luma_max: luma + LUMA_SPREAD,
        looks: 5.0,
        saturation: 0.0,
        hue_cos: 0.0,
        hue_sin: 0.0,
    }
}
