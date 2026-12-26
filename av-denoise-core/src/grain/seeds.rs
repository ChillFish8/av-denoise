use std::collections::HashMap;

use super::consts::AR_COEFFS;
use super::template::{TemplatePlane, seed_sigma};

/// The film grain seeds a frame can draw its template from.
///
/// The 135 seeds are pre-vetted against AV1 §7.18.3.5 LFSR run caps (1080p, 4K UHD, 4K DCI,
/// non-zero row seeds, and non-zero chroma masks) and ranked by white-noise 1D marginal banding,
/// then ordered by Murmur3 hash so the 8-seed probe prefix is representative.
pub(crate) const FGSE_SEEDS: [u16; 135] = [
    61758, 21942, 3209, 40332, 9033, 9678, 5211, 8117, 37714, 26226, 57263, 869, 5262, 4292, 1019, 16002,
    31641, 34159, 10484, 48204, 23245, 1419, 37396, 31628, 33259, 39411, 7245, 22641, 64432, 39627, 43073,
    3233, 58231, 52768, 23309, 24792, 22309, 58497, 26208, 57422, 19755, 12306, 16407, 40811, 53230, 12057,
    12527, 18770, 3067, 41992, 2693, 3288, 64155, 34317, 62283, 24372, 27286, 15748, 62929, 48983, 13182,
    43953, 4612, 42115, 45819, 48877, 62275, 22157, 48074, 22825, 39933, 63866, 32405, 15795, 25632, 6453,
    39102, 23128, 6131, 700, 51461, 50482, 64046, 40870, 13654, 13933, 57960, 1067, 3095, 49023, 34356,
    26618, 64757, 51779, 4313, 36768, 30762, 16581, 48329, 64426, 32963, 48493, 48757, 19351, 38561, 45605,
    41822, 31192, 46256, 41830, 26488, 459, 12476, 30901, 59169, 26188, 30486, 62199, 11009, 13107, 19016,
    44507, 8856, 7515, 33001, 8476, 25957, 15427, 1316, 10051, 29404, 65095, 42816, 29325, 13780,
];

/// The seed a frame draws when none is held over from before.
#[cfg(test)]
pub(crate) fn fresh_seed(frame: u64) -> u16 {
    let index = frame % FGSE_SEEDS.len() as u64;

    FGSE_SEEDS[index as usize]
}

type SigmaKey = ([i32; AR_COEFFS], u32, u32, TemplatePlane, u16);

/// A cache of the grain std each seed's template has.
#[derive(Debug, Default)]
pub(crate) struct SeedSigmas {
    sigmas: HashMap<SigmaKey, f64>,
}

impl SeedSigmas {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn sigma(
        &mut self,
        coeffs: &[i32; AR_COEFFS],
        ar_shift: u32,
        grain_scale_shift: u32,
        plane: TemplatePlane,
        seed: u16,
    ) -> f64 {
        let key = (*coeffs, ar_shift, grain_scale_shift, plane, seed);

        *self
            .sigmas
            .entry(key)
            .or_insert_with(|| seed_sigma(coeffs, ar_shift, grain_scale_shift, plane, seed))
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.sigmas.len()
    }
}
