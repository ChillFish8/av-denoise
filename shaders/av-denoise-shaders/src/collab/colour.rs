use super::PATCH_SIZE;
use crate::helpers::read_unchecked;
use crate::noise::colour::COLOUR_CELLS;
use crate::noise::colour_fit::{ColourTableDivisors, colour_gain_pair};
use crate::noise::{CHROMA_CENTRE, COLOUR_MEAN_FIELDS, NOISE_BLOCK};

/// Where a reference patch reads the colour gains of its thresholds.
#[derive(Clone, Copy)]
pub struct PatchColour {
    /// Block index in the colour means grid that holds the patch's centre.
    pub block: u32,
    /// Factor turning a normalised sample into the 8-bit scale the gain tables use.
    pub scale: f32,
    /// Non-zero when colour gains apply.
    pub on: u32,
}

/// The colour lookup of the patch whose top-left is `(ref_x, ref_y)` in a plane `width` wide.
#[inline(always)]
pub fn patch_colour(ref_x: u32, ref_y: u32, scale: f32, on: u32, width: u32) -> PatchColour {
    let blocks_x = width.div_ceil(NOISE_BLOCK);
    let half_patch = PATCH_SIZE / 2;
    let block_x = (ref_x + half_patch) / NOISE_BLOCK;
    let block_y = (ref_y + half_patch) / NOISE_BLOCK;

    PatchColour {
        block: block_y * blocks_x + block_x,
        scale,
        on,
    }
}

/// The gains of the Cb and Cr thresholds at a patch of normalised mean `patch_cb` and `patch_cr`.
///
/// Every gain is 1 while `colour.on` is 0.
#[inline(always)]
pub fn threshold_gains(
    colour_gains: &[f32],
    colour_means: &[f32],
    colour: PatchColour,
    patch_cb: f32,
    patch_cr: f32,
    divisors: ColourTableDivisors,
) -> (f32, f32) {
    let mut cb_gain = 1.0_f32;
    let mut cr_gain = 1.0_f32;

    if colour.on != 0 {
        let mean_base = colour.block * COLOUR_MEAN_FIELDS;
        let block_luma = read_unchecked(colour_means, mean_base);
        let scaled_cb = patch_cb * colour.scale;
        let scaled_cr = patch_cr * colour.scale;
        let centred_cb = scaled_cb - CHROMA_CENTRE;
        let centred_cr = scaled_cr - CHROMA_CENTRE;
        let bases = (0, COLOUR_CELLS);
        let (table_cb_gain, table_cr_gain) =
            colour_gain_pair(colour_gains, bases, block_luma, centred_cb, centred_cr, divisors);
        cb_gain = table_cb_gain;
        cr_gain = table_cr_gain;
    }

    (cb_gain, cr_gain)
}
