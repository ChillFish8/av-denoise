use super::constants::STACK_MEMBERS;
use crate::collab::geometry::cell_map_len;

/// The values of one cell reading, in 8-bit codes or codes squared.
///
/// A reading holds [FIELDS](crate::noise::scene::cells::cell_fields::FIELDS) values, one per field
/// index below.
pub(crate) mod cell_fields {
    /// The grain level, the per-pixel temporal variance of the merged stack averaged over the cell.
    ///
    /// It is NaN when the cell has fewer than 2 looks.
    pub const LEVEL: u32 = 0;
    /// The mean squared gradient of the temporal mean.
    pub const GRADIENT: u32 = 1;
    /// The mean squared high-pass of the temporal mean, the mean less its 3x3 box blur.
    pub const DETAIL: u32 = 2;
    /// The median member speed, in pixels per frame.
    pub const MOTION: u32 = 3;
    /// Half the mean squared difference of members 1 frame apart.
    pub const LAG1: u32 = 4;
    /// Half the mean squared difference of members 2 frames apart.
    pub const LAG2: u32 = 5;
    /// The mean of the temporal mean.
    pub const LUMA: u32 = 6;
    pub const LUMA_MIN: u32 = 7;
    pub const LUMA_MAX: u32 = 8;
    /// The cell's mean Cb, 128 until the cell colour pass writes it.
    pub const CB: u32 = 9;
    /// The cell's mean Cr, 128 until the cell colour pass writes it.
    pub const CR: u32 = 10;
    /// The independent members of the stack, the centre included.
    #[cfg(test)]
    pub const LOOKS: u32 = 11;
    pub const FIELDS: u32 = 12;
}

/// The lowest 8-bit TV code a cell may touch and still join the fit.
const CLIP_LOW_CODE: f64 = 17.0;

/// The highest 8-bit TV code a cell may touch and still join the fit.
const CLIP_HIGH_CODE: f64 = 234.0;

/// The lowest 8-bit TV chroma code.
const CHROMA_CLIP_LOW_CODE: f64 = 16.0;

/// The highest 8-bit TV chroma code.
const CHROMA_CLIP_HIGH_CODE: f64 = 240.0;

/// The 8-bit TV black level.
const TV_BLACK: f64 = 16.0;

/// The 8-bit TV luma span, from black to white.
const TV_SPAN: f64 = 219.0;

/// The largest 8-bit code, the scale cell readings use.
const CODE_MAX: f64 = 255.0;

/// The clip limits of a `bit_depth`-bit video, in the 8-bit codes cell readings use.
///
/// They are 17 and 234 in 8-bit TV range, the same levels in TV range at other depths, and those
/// levels mapped from TV to full range for full-range video.
pub(crate) fn clip_limits(bit_depth: u32, full_range: bool) -> (f32, f32) {
    let low = clip_level(CLIP_LOW_CODE, bit_depth, full_range);
    let high = clip_level(CLIP_HIGH_CODE, bit_depth, full_range);

    (low as f32, high as f32)
}

/// The chroma clip limits of a `bit_depth`-bit video, in the 8-bit codes cell readings use.
///
/// They are 16 and 240 in 8-bit TV range, scaled for bit depth at other TV depths, and 0 and 255
/// for full-range video.
#[cfg_attr(not(test), expect(dead_code, reason = "used by chroma scene fitting"))]
pub(crate) fn chroma_clip_limits(bit_depth: u32, full_range: bool) -> (f32, f32) {
    if full_range {
        return (0.0, CODE_MAX as f32);
    }

    let low = tv_code_level(CHROMA_CLIP_LOW_CODE, bit_depth);
    let high = tv_code_level(CHROMA_CLIP_HIGH_CODE, bit_depth);

    (low as f32, high as f32)
}

fn clip_level(code: f64, bit_depth: u32, full_range: bool) -> f64 {
    if full_range {
        return (code - TV_BLACK) * CODE_MAX / TV_SPAN;
    }

    tv_code_level(code, bit_depth)
}

fn tv_code_level(code: f64, bit_depth: u32) -> f64 {
    let depth_scale = 2f64.powi(bit_depth as i32 - 8);
    let depth_max = 2f64.powi(bit_depth as i32) - 1.0;

    code * depth_scale * CODE_MAX / depth_max
}

/// The lags of a cell stack, the four held lags nearest the centre in ascending order.
///
/// A lag nearer the centre wins, and the earlier of two lags as near.
pub(crate) fn stack_lags(held: &[i32]) -> Vec<i32> {
    let mut nearest = held.to_vec();
    nearest.sort_by_key(|lag| (lag.unsigned_abs(), *lag));
    nearest.truncate(STACK_MEMBERS as usize);
    nearest.sort_unstable();

    nearest
}

/// Values in the cell readings of a `width` by `height` frame, cells in row order.
///
/// Each cell holds [FIELDS](crate::noise::scene::cells::cell_fields::FIELDS) values.
pub(crate) fn cell_readings_len(width: u32, height: u32) -> usize {
    cell_map_len(width, height) * cell_fields::FIELDS as usize
}
