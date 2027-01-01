#![cfg_attr(target_arch = "spirv", no_std)]
#![cfg_attr(target_arch = "spirv", feature(asm_experimental_arch))]
#![cfg_attr(not(feature = "all"), allow(dead_code, unused_imports, unused_macros))]
#![feature(f16)]
#![feature(macro_metavar_expr_concat)]

mod helpers;
mod shared;
mod sized;

#[cfg(any(
    feature = "core-collab",
    feature = "collab-fused-f32",
    feature = "collab-fused-f16"
))]
pub mod collab;
#[cfg(feature = "core-misc")]
pub mod engine;
#[cfg(feature = "core-misc")]
pub mod grain;
#[cfg(any(feature = "core-motion", feature = "core-misc"))]
pub mod motion;
#[cfg(feature = "core-misc")]
pub mod nl4d;
#[cfg(any(
    feature = "core-nlmeans",
    feature = "nlmeans-window-single",
    feature = "nlmeans-window-pair"
))]
pub mod nlmeans;
#[cfg(any(
    feature = "core-noise",
    feature = "core-motion",
    feature = "core-nlmeans",
    feature = "core-collab",
    feature = "core-misc",
    feature = "nlmeans-window-pair",
    feature = "collab-fused-f32",
    feature = "collab-fused-f16"
))]
pub mod noise;
#[cfg(feature = "core-misc")]
pub mod tests;

/// The subgroup size each listed entry point requires, by entry name.
///
/// Each size is the wave size CubeCL's kernel runs at on RADV. The serial probes run on a subgroup
/// wider than their workgroup.
pub const ENTRY_SUBGROUP_SIZES: &[(&str, u32)] = &[
    ("mc_block_match_coarse_deep", 64),
    ("mc_block_match_coarse_refit", 64),
    ("mc_block_match_coarse_serial_probe", 64),
    ("mc_block_match_fine_refine", 32),
    ("mc_block_match_fine_sad", 64),
    ("mc_block_match_fine_sad_model", 64),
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
    ("collab_filter_lds_g4_c1", 32),
    ("collab_filter_lds_g4_c2", 32),
    ("collab_filter_lds_g8_c1", 64),
    ("collab_filter_lds_g8_c2", 64),
    ("collab_filter_lds_g16_c1", 64),
    ("collab_filter_lds_g16_c2", 64),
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
    ("collab_search_strip_c1_f32", 64),
    ("collab_search_strip_c2_f32", 64),
    ("collab_search_strip_c1_f16", 64),
    ("collab_search_strip_c2_f16", 64),
    ("collab_search_box_wide_w32_c1_f32_r9", 32),
    ("collab_search_box_wide_w32_c1_f16_r9", 32),
    ("collab_search_box_wide_w32_c2_f16_r9", 32),
    ("collab_search_box_wide_w64_c1_f32_r9", 64),
    ("collab_search_box_wide_w64_c1_f16_r9", 64),
    ("collab_search_box_wide_w64_c2_f16_r9", 64),
    ("collab_fused_g4_c1_f32_r9", 32),
    ("collab_fused_g4_c1_f32_r16", 32),
    ("collab_fused_g8_c1_f32_r9", 64),
    ("collab_fused_g8_c1_f32_r16", 64),
    ("collab_fused_g16_c1_f32_r9", 64),
    ("collab_fused_g16_c1_f32_r16", 64),
    ("collab_fused_g4_c2_f32", 32),
    ("collab_fused_g8_c2_f32", 64),
    ("collab_fused_g16_c2_f32", 64),
    ("collab_fused_tiled_g4_c1_f32_r9", 32),
    ("collab_fused_tiled_g4_c1_f32_r16", 32),
    ("collab_fused_tiled_g4_c2_f32_r9", 32),
    ("collab_fused_tiled_g4_c2_f32_r16", 32),
    ("collab_fused_tiled_g8_c1_f32_r9", 64),
    ("collab_fused_tiled_g8_c1_f32_r16", 64),
    ("collab_fused_tiled_g8_c2_f32_r9", 64),
    ("collab_fused_tiled_g8_c2_f32_r16", 64),
    ("collab_fused_tiled_g16_c1_f32_r9", 64),
    ("collab_fused_tiled_g16_c1_f32_r16", 64),
    ("collab_fused_tiled_g16_c2_f32_r9", 64),
    ("collab_fused_g4_c1_f16_r9", 32),
    ("collab_fused_g4_c1_f16_r16", 32),
    ("collab_fused_g8_c1_f16_r9", 64),
    ("collab_fused_g8_c1_f16_r16", 64),
    ("collab_fused_g16_c1_f16_r9", 64),
    ("collab_fused_g16_c1_f16_r16", 64),
    ("collab_fused_g4_c2_f16", 32),
    ("collab_fused_g8_c2_f16", 64),
    ("collab_fused_g16_c2_f16", 64),
    ("collab_fused_tiled_g4_c1_f16_r9", 32),
    ("collab_fused_tiled_g4_c1_f16_r16", 32),
    ("collab_fused_tiled_g4_c2_f16_r9", 32),
    ("collab_fused_tiled_g4_c2_f16_r16", 32),
    ("collab_fused_tiled_g8_c1_f16_r9", 64),
    ("collab_fused_tiled_g8_c1_f16_r16", 64),
    ("collab_fused_tiled_g8_c2_f16_r9", 64),
    ("collab_fused_tiled_g8_c2_f16_r16", 64),
    ("collab_fused_tiled_g16_c1_f16_r9", 64),
    ("collab_fused_tiled_g16_c1_f16_r16", 64),
    ("collab_fused_tiled_g16_c2_f16_r9", 64),
    ("collab_fused_tiled_g16_c2_f16_r16", 64),
    ("flow_ic_subpixel_sub32_b4", 32),
    ("flow_ic_subpixel_sub32_b8", 32),
    ("flow_ic_subpixel_sub16_b8", 16),
    ("flow_ic_subpixel_sub16_b16", 16),
    ("flow_pm_l0_int_refine_sub32_b4", 32),
    ("flow_pm_l0_int_refine_sub32_b8", 32),
    ("flow_pm_l0_int_refine_sub16_b8", 16),
    ("flow_pm_l0_int_refine_sub64_b4", 64),
];
