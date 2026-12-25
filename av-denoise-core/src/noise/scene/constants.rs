use crate::collab::geometry::CELL_SIZE;

/// Members of a cell stack besides its centre.
pub const STACK_MEMBERS: u32 = 4;

/// The words of one member's lag table entry.
///
/// They are the member's lag as an `i32`, the element offsets of its vectors, confidence, and
/// stats in the pass ring, and 1 when the member is present.
pub const MEMBER_WORDS: u32 = 5;

/// Minimum forward-backward confidence required for a member lag to join a cell stack.
#[expect(dead_code, reason = "mirrors CONF_SCENE_MIN in scene_cell_readings shader")]
pub const CONF_SCENE_MIN: f32 = 0.25;

/// Units in one cube of `scene_cell_readings`, one per pixel of a cell.
pub const CELL_UNITS: u32 = CELL_SIZE * CELL_SIZE;

/// Units in one cube of `scene_cell_colour`, one per cell.
pub const COLOUR_UNITS: u32 = 64;

/// Units in one cube of `scene_map_predict`, one per cell.
pub const PREDICT_UNITS: u32 = 64;

/// The coefficient word that is 1 for a flat fit.
pub const COEFF_FLAT: u32 = 0;

/// The coefficient word holding a flat fit's standard deviation in 8-bit codes.
pub const COEFF_FLAT_SIGMA: u32 = 1;

/// The coefficient word that is 1 when the fit keeps the 3-parameter luma curve.
pub const COEFF_LUMA: u32 = 2;

/// The coefficient word that is 1 when the fit keeps the saturation terms.
pub const COEFF_SATURATION: u32 = 3;

/// The coefficient word that is 1 when the fit keeps the hue terms.
pub const COEFF_HUE: u32 = 4;

/// The coefficient word holding the maximum predicted standard deviation, or 0 when uncapped.
pub const COEFF_MAX_SIGMA: u32 = 5;

/// The first coefficient word of the design column weights.
pub const COEFF_BETA: u32 = 6;

/// The luma basis columns a fit with the luma group keeps (`1`, `y`, `y * (1 - y)`).
pub(crate) const LUMA_PARAMS: u32 = 3;

/// The most design columns a fit holds, 3 luma parameters, 2 saturation and 2 hue terms.
pub const COEFF_COLUMNS: u32 = LUMA_PARAMS + 4;

/// The words of the coefficient buffer.
pub const COEFF_WORDS: u32 = COEFF_BETA + COEFF_COLUMNS;
