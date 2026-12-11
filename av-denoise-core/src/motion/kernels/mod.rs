mod block_match;
mod candidates;
mod chroma_map;
mod compensate;
mod global;
mod helpers;
mod pyramid;

#[cfg(test)]
pub(crate) mod tests;

pub use self::block_match::{
    BLOCK_MATCH_THREADS,
    coarse_match_threads,
    mc_block_match_coarse,
    mc_block_match_fine,
};

const _: () = assert!(
    BLOCK_MATCH_THREADS == crate::motion::constants::BLOCK_MATCH_THREADS,
    "motion::constants::BLOCK_MATCH_THREADS must match block_match::BLOCK_MATCH_THREADS"
);
pub use self::chroma_map::{mc_map_luma_confidence, mc_map_luma_fields};
pub use self::compensate::mc_warp;
pub use self::global::{
    mc_block_means,
    mc_compose_models,
    mc_fit_bands,
    mc_fit_finish,
    mc_fit_sums,
    mc_model_identity,
};
pub use self::pyramid::{mc_box_rows, mc_downscale, mc_extract_luma, mc_high_pass_cols};
