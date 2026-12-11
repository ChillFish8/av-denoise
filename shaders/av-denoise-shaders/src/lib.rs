#![cfg_attr(target_arch = "spirv", no_std)]
#![cfg_attr(target_arch = "spirv", feature(asm_experimental_arch))]
#![feature(f16)]
#![feature(macro_metavar_expr_concat)]

mod helpers;
mod shared;
mod sized;

pub mod collab;
pub mod engine;
pub mod motion;
pub mod nl4d;
pub mod nlmeans;
pub mod noise;
pub mod tests;

/// The subgroup size each listed entry point requires, by entry name.
///
/// Each size is the wave size CubeCL's kernel runs at on RADV. The serial probes run on a subgroup
/// wider than their workgroup.
pub const ENTRY_SUBGROUP_SIZES: &[(&str, u32)] = &[
    ("mc_block_match_coarse_deep", 64),
    ("mc_block_match_coarse_refit", 32),
    ("mc_block_match_coarse_serial_probe", 64),
    ("mc_block_match_fine_refine", 32),
    ("mc_block_match_fine_sad", 32),
    ("mc_block_match_fine_sad_model", 32),
    ("mc_block_match_fine_serial_probe", 64),
    ("subgroup_probe_full", 64),
    ("subgroup_probe_partial", 64),
    ("collab_divergent_shuffle_probe", 64),
    ("collab_insert_probe", 64),
    ("collab_pooled_probe", 64),
    ("collab_reduce_probe", 64),
    ("collab_vote_probe_32", 32),
    ("collab_vote_probe_64", 64),
    ("collab_filter_g4_c1", 32),
    ("collab_filter_g4_c2", 32),
    ("collab_filter_g8_c1", 64),
    ("collab_filter_g8_c2", 64),
    ("collab_filter_g16_c1", 64),
    ("collab_filter_g16_c2", 64),
    ("collab_search_c1_f32_r9", 64),
    ("collab_search_c1_f32_r16", 64),
    ("collab_search_c2_f32", 64),
    ("collab_search_tiled_c1_f32_r9", 64),
    ("collab_search_tiled_c1_f32_r16", 64),
    ("collab_search_tiled_c2_f32_r9", 64),
    ("collab_search_tiled_c2_f32_r16", 64),
    ("collab_search_c1_f16_r9", 64),
    ("collab_search_c1_f16_r16", 64),
    ("collab_search_c2_f16", 64),
    ("collab_search_tiled_c1_f16_r9", 64),
    ("collab_search_tiled_c1_f16_r16", 64),
    ("collab_search_tiled_c2_f16_r9", 64),
    ("collab_search_tiled_c2_f16_r16", 64),
];
