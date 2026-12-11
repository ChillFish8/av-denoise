mod cells;
mod colour;
mod predict;

pub use self::cells::{CELL_UNITS, MEMBER_WORDS, STACK_MEMBERS, scene_cell_readings};
pub use self::colour::{COLOUR_UNITS, scene_cell_colour};
pub use self::predict::{
    COEFF_BETA,
    COEFF_FLAT,
    COEFF_FLAT_LEVEL,
    COEFF_HUE,
    COEFF_LUMA,
    COEFF_SATURATION,
    COEFF_WORDS,
    PREDICT_UNITS,
    scene_map_predict,
};

const _: () = {
    assert!(CELL_UNITS == crate::noise::scene::constants::CELL_UNITS);
    assert!(COLOUR_UNITS == crate::noise::scene::constants::COLOUR_UNITS);
    assert!(MEMBER_WORDS == crate::noise::scene::constants::MEMBER_WORDS);
    assert!(PREDICT_UNITS == crate::noise::scene::constants::PREDICT_UNITS);
    assert!(STACK_MEMBERS == crate::noise::scene::constants::STACK_MEMBERS);
    assert!(COEFF_FLAT == crate::noise::scene::constants::COEFF_FLAT);
    assert!(COEFF_FLAT_LEVEL == crate::noise::scene::constants::COEFF_FLAT_LEVEL);
    assert!(COEFF_LUMA == crate::noise::scene::constants::COEFF_LUMA);
    assert!(COEFF_SATURATION == crate::noise::scene::constants::COEFF_SATURATION);
    assert!(COEFF_HUE == crate::noise::scene::constants::COEFF_HUE);
    assert!(COEFF_BETA == crate::noise::scene::constants::COEFF_BETA);
    assert!(COEFF_WORDS == crate::noise::scene::constants::COEFF_WORDS);
};
