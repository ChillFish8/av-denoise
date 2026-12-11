mod colour;
mod colour_fit;
mod derive;
pub(crate) mod grain_autocov;
mod history;
mod sample;
mod select;
mod spectrum;
mod stats;
mod window;

pub use self::colour::{
    noise_colour_accumulate,
    noise_colour_clear,
    noise_colour_levels,
    noise_colour_means,
    noise_colour_window,
};
pub(crate) use self::colour_fit::colour_gain_pair;
#[cfg(test)]
pub(crate) use self::colour_fit::colour_table_value;
pub use self::colour_fit::{
    noise_colour_fit_base,
    noise_colour_fit_ceilings,
    noise_colour_fit_gains,
    noise_colour_fit_kernel,
    noise_colour_fit_table,
};
pub use self::history::noise_record;
pub use self::sample::{noise_block_accept, noise_block_derive, noise_sample_finish};
pub use self::select::noise_select_histogram;
#[cfg(test)]
pub use self::select::noise_select_resolve;
pub(crate) use self::select::{key_value, order_key};
pub(crate) use self::spectrum::{
    SPECTRUM_CELL_WORDS,
    SPECTRUM_CUBE_CELLS,
    SPECTRUM_CUBE_THREADS,
    spectrum_cells,
};
pub use self::spectrum::{noise_spectrum_cells, noise_spectrum_finish};
pub use self::stats::{
    nlm_noise_partial,
    nlm_noise_reduce,
    nlm_temporal_noise_stats,
    nlm_temporal_stats_zero,
    nlm_temporal_stats_zero_on_cut,
};
pub use self::window::noise_window_fold;

const _: () = {
    assert!(SPECTRUM_CELL_WORDS == crate::noise::constants::SPECTRUM_CELL_WORDS);
    assert!(SPECTRUM_CUBE_CELLS == crate::noise::constants::SPECTRUM_CUBE_CELLS);
    assert!(SPECTRUM_CUBE_THREADS == crate::noise::constants::SPECTRUM_CUBE_THREADS);
    assert!(spectrum_cells(1920, 1080) == crate::noise::constants::spectrum_cells(1920, 1080));
};
