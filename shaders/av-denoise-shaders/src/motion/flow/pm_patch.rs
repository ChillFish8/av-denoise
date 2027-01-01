#[cfg(target_arch = "spirv")]
use super::{ternary_census_dist, unpack_chroma_u16x2};
use crate::helpers::read_unchecked;
#[cfg(target_arch = "spirv")]
use crate::helpers::{clamp_fast, fmax, fmin, sclamp, unroll, write_unchecked};

/// Workgroup side for coarse-to-fine PatchMatch initialization kernels.
pub(super) const TILE: u32 = 16;

/// Coarse search radius (`±8` coarse pixels = `±128` full-res px at `L3`, `±256` px at `L4`).
pub(super) const COARSE_RADIUS: i32 = 8;

/// Reference tile side (`16 + 2 = 18` for 3x3 patch halo).
pub(super) const REF_SIDE: u32 = TILE + 2;

/// Reference tile element count (`18 * 18 = 324`).
pub(super) const REF_LEN: usize = (REF_SIDE * REF_SIDE) as usize;

/// Packed `unorm16x2` luma words per reference tile row (`18 / 2 = 9`).
pub(super) const REF_LUMA_ROW_WORDS: u32 = REF_SIDE / 2;

/// Packed `unorm16x2` reference luma word count (`9 * 18 = 162`, `648 B`).
pub(super) const REF_LUMA_WORDS: usize = (REF_LUMA_ROW_WORDS * REF_SIDE) as usize;

/// Target tile side (`16 + 2 * 8 + 2 = 34` for `±8` search + 3x3 patch halo).
pub(super) const TGT_SIDE: u32 = TILE + (COARSE_RADIUS as u32) * 2 + 2;

/// Target tile element count (`34 * 34 = 1156`).
pub(super) const TGT_LEN: usize = (TGT_SIDE * TGT_SIDE) as usize;

/// Packed `unorm16x2` luma words per target tile row (`34 / 2 = 17`).
pub(super) const TGT_LUMA_ROW_WORDS: u32 = TGT_SIDE / 2;

/// Packed `unorm16x2` target luma word count (`17 * 34 = 578`, `2,312 B`).
pub(super) const TGT_LUMA_WORDS: usize = (TGT_LUMA_ROW_WORDS * TGT_SIDE) as usize;

/// Normalization factor for 3x3 Ternary Census distance (`9 * 32 = 288`).
pub(super) const INV_CENSUS_3X3: f32 = 1.0 / 288.0;

/// Reciprocal of 9 for 3x3 patch averages.
pub(super) const INV_9: f32 = 1.0 / 9.0;

/// Lower 12-edge 3x3 Census self-dissimilarity threshold below which a patch is treated as flat
/// or a smooth linear illumination ramp.
#[cfg(target_arch = "spirv")]
const CENSUS_VAR_LO: f32 = 16.0;

/// Reciprocal ramp width (`1 / (40 - 16)`) mapping 12-edge Census variation into `0.0..=1.0`.
#[cfg(target_arch = "spirv")]
const CENSUS_VAR_INV_SPAN: f32 = 1.0 / 24.0;

/// Lower 3x3 demeaned perceptual luma MAD threshold below which luma is treated as flat/shaded.
#[cfg(target_arch = "spirv")]
const LUMA_STRUCT_LO: f32 = 0.018;

/// Reciprocal ramp width (`1 / (0.045 - 0.018)`) mapping luma MAD into `0.0..=1.0`.
#[cfg(target_arch = "spirv")]
const LUMA_STRUCT_INV_SPAN: f32 = 1.0 / 0.027;

/// Lower 3x3 demeaned chroma MAD threshold below which chroma is treated as flat/noisy.
#[cfg(target_arch = "spirv")]
const CHROMA_STRUCT_LO: f32 = 0.04;

/// Reciprocal ramp width (`1 / (0.10 - 0.04)`) mapping chroma MAD into `0.0..=1.0`.
#[cfg(target_arch = "spirv")]
const CHROMA_STRUCT_INV_SPAN: f32 = 1.0 / 0.06;

/// Upper anchor `data_cost` threshold above which match-quality gating falls back to `weight_smooth`.
#[cfg(target_arch = "spirv")]
const MATCH_COST_HI: f32 = 0.025;

/// Reciprocal ramp width (`1 / (0.025 - 0.010)`) mapping `anchor_data_cost` into `0.0..=1.0`.
#[cfg(target_arch = "spirv")]
const MATCH_COST_INV_SPAN: f32 = 1.0 / 0.015;

/// Preloaded and mean-removed 3x3 luma + census reference patch.
#[derive(Clone, Copy)]
pub(super) struct RefPatchLuma {
    pub census: [u32; 9],
    pub luma_d: [f32; 9],
}

impl RefPatchLuma {
    #[inline(always)]
    pub(super) const fn zeroed() -> Self {
        Self {
            census: [0; 9],
            luma_d: [0.0; 9],
        }
    }
}

/// Preloaded and mean-removed 3x3 chroma reference patch.
#[derive(Clone, Copy)]
pub(super) struct RefPatchChroma {
    pub cb_d: [f32; 9],
    pub cr_d: [f32; 9],
}

impl RefPatchChroma {
    #[inline(always)]
    pub(super) const fn zeroed() -> Self {
        Self {
            cb_d: [0.0; 9],
            cr_d: [0.0; 9],
        }
    }
}

/// Capped L1 smoothness penalty against the spatial median flow `(med_x, med_y)`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(super) fn smooth_penalty(
    vx: i32,
    vy: i32,
    med_x: f32,
    med_y: f32,
    weight_smooth: f32,
    smooth_cap: f32,
) -> f32 {
    let dist = fmin((vx as f32 - med_x).abs() + (vy as f32 - med_y).abs(), smooth_cap);

    weight_smooth * dist
}

/// Maps 3x3 demeaned chroma MAD into a `0.0..=1.0` structure score.
#[cfg(target_arch = "spirv")]
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn chroma_structure_t(ref_chroma: &RefPatchChroma) -> f32 {
    let mut chroma_abs_sum = 0.0_f32;
    unroll!(K in 0..9 => {
        chroma_abs_sum += read_unchecked(&ref_chroma.cb_d, K).abs()
            + read_unchecked(&ref_chroma.cr_d, K).abs();
    });
    let chroma_mad = chroma_abs_sum * INV_9;

    clamp_fast((chroma_mad - CHROMA_STRUCT_LO) * CHROMA_STRUCT_INV_SPAN, 0.0, 1.0)
}

/// Computes a per-block smoothness weight interpolating between `weight_smooth_flat` on
/// well-matched flat walls or smooth linear ramps and `weight_smooth` on textured, edge,
/// chroma-edge, or high-cost mismatched patches.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(super) fn effective_smooth_weight<const HAS_CHROMA: bool>(
    ref_luma: &RefPatchLuma,
    ref_chroma: &RefPatchChroma,
    anchor_data_cost: f32,
    weight_smooth: f32,
    weight_smooth_flat: f32,
) -> f32 {
    let c0 = read_unchecked(&ref_luma.census, 0);
    let c1 = read_unchecked(&ref_luma.census, 1);
    let c2 = read_unchecked(&ref_luma.census, 2);
    let c3 = read_unchecked(&ref_luma.census, 3);
    let c4 = read_unchecked(&ref_luma.census, 4);
    let c5 = read_unchecked(&ref_luma.census, 5);
    let c6 = read_unchecked(&ref_luma.census, 6);
    let c7 = read_unchecked(&ref_luma.census, 7);
    let c8 = read_unchecked(&ref_luma.census, 8);

    // 12 four-connected edges of the 3x3 reference patch: zero on both flat walls and smooth
    // linear illumination ramps, and bounded against single-block Census noise flips.
    let census_var = ternary_census_dist(c0, c1)
        + ternary_census_dist(c1, c2)
        + ternary_census_dist(c3, c4)
        + ternary_census_dist(c4, c5)
        + ternary_census_dist(c6, c7)
        + ternary_census_dist(c7, c8)
        + ternary_census_dist(c0, c3)
        + ternary_census_dist(c3, c6)
        + ternary_census_dist(c1, c4)
        + ternary_census_dist(c4, c7)
        + ternary_census_dist(c2, c5)
        + ternary_census_dist(c5, c8);

    let mut luma_abs_sum = 0.0_f32;
    unroll!(K in 0..9 => {
        luma_abs_sum += read_unchecked(&ref_luma.luma_d, K).abs();
    });
    let luma_mad = luma_abs_sum * INV_9;
    let luma_mad_struct = clamp_fast((luma_mad - LUMA_STRUCT_LO) * LUMA_STRUCT_INV_SPAN, 0.0, 1.0);

    let census_struct = clamp_fast((census_var as f32 - CENSUS_VAR_LO) * CENSUS_VAR_INV_SPAN, 0.0, 1.0);
    let luma_struct = fmax(census_struct, luma_mad_struct);
    let structure_t = if HAS_CHROMA {
        fmax(luma_struct, chroma_structure_t(ref_chroma))
    } else {
        luma_struct
    };
    let match_t = clamp_fast((MATCH_COST_HI - anchor_data_cost) * MATCH_COST_INV_SPAN, 0.0, 1.0);
    let flat_t = (1.0 - structure_t) * match_t;
    let flat_weight = fmax(weight_smooth, weight_smooth_flat);

    weight_smooth + flat_t * (flat_weight - weight_smooth)
}

/// Unpacks one luma sample from a horizontally-packed `unorm16x2` shared tile.
#[inline(always)]
pub(super) fn unpack_tiled_luma<const N: usize>(packed: &[u32; N], row_words: u32, tx: u32, ty: u32) -> f32 {
    let word = read_unchecked(packed, ty * row_words + (tx >> 1));
    let quantized = if (tx & 1) == 0 { word & 0xFFFF } else { word >> 16 };

    quantized as f32 * (1.0 / 65535.0)
}

/// Preloads and demeans the 3x3 luma + census reference patch from global memory.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "loads 3x3 luma and census reference patch across prev and curr buffers"
)]
pub(super) fn load_ref_patch_global_luma(
    dir: u32,
    prev_luma: &[f32],
    prev_census: &[u32],
    curr_luma: &[f32],
    curr_census: &[u32],
    width: u32,
    height: u32,
    level_offset: u32,
    px: i32,
    py: i32,
) -> RefPatchLuma {
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;

    let mut census = [0_u32; 9];
    let mut src_vals = [0.0_f32; 9];
    let mut src_sum = 0.0_f32;

    unroll!(DY_U in 0..3 => {
        let dy = DY_U as i32 - 1;
        let sy = sclamp(py + dy, 0, max_y) as u32;
        let s_row = level_offset + sy * width;

        unroll!(DX_U in 0..3 => {
            const SLOT: u32 = DY_U * 3 + DX_U;
            let dx = DX_U as i32 - 1;
            let sx = sclamp(px + dx, 0, max_x) as u32;
            let s_idx = s_row + sx;
            let (sc, sl) = if dir == 0 {
                (read_unchecked(prev_census, s_idx), read_unchecked(prev_luma, s_idx))
            } else {
                (read_unchecked(curr_census, s_idx), read_unchecked(curr_luma, s_idx))
            };
            write_unchecked(&mut census, SLOT, sc);
            write_unchecked(&mut src_vals, SLOT, sl);
            src_sum += sl;
        });
    });

    let src_mean = src_sum * INV_9;
    let mut luma_d = [0.0_f32; 9];
    unroll!(K in 0..9 => {
        write_unchecked(&mut luma_d, K, read_unchecked(&src_vals, K) - src_mean);
    });

    RefPatchLuma { census, luma_d }
}

/// Preloads and demeans the 3x3 luma, census, and chroma reference patches from global memory in
/// one fused 9-tap pass.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "loads 3x3 luma, census, and chroma reference patches across prev and curr buffers"
)]
pub(super) fn load_ref_patch_global_with_chroma(
    dir: u32,
    prev_luma: &[f32],
    prev_census: &[u32],
    curr_luma: &[f32],
    curr_census: &[u32],
    prev_chroma: &[u32],
    curr_chroma: &[u32],
    width: u32,
    height: u32,
    level_offset: u32,
    px: i32,
    py: i32,
) -> (RefPatchLuma, RefPatchChroma) {
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;

    let mut census = [0_u32; 9];
    let mut src_vals = [0.0_f32; 9];
    let mut src_sum = 0.0_f32;
    let mut src_cb = [0.0_f32; 9];
    let mut src_cr = [0.0_f32; 9];
    let mut src_cb_sum = 0.0_f32;
    let mut src_cr_sum = 0.0_f32;

    unroll!(DY_U in 0..3 => {
        let dy = DY_U as i32 - 1;
        let sy = sclamp(py + dy, 0, max_y) as u32;
        let s_row = level_offset + sy * width;

        unroll!(DX_U in 0..3 => {
            const SLOT: u32 = DY_U * 3 + DX_U;
            let dx = DX_U as i32 - 1;
            let sx = sclamp(px + dx, 0, max_x) as u32;
            let s_idx = s_row + sx;
            let (sc, sl, s_packed) = if dir == 0 {
                (
                    read_unchecked(prev_census, s_idx),
                    read_unchecked(prev_luma, s_idx),
                    read_unchecked(prev_chroma, s_idx),
                )
            } else {
                (
                    read_unchecked(curr_census, s_idx),
                    read_unchecked(curr_luma, s_idx),
                    read_unchecked(curr_chroma, s_idx),
                )
            };
            write_unchecked(&mut census, SLOT, sc);
            write_unchecked(&mut src_vals, SLOT, sl);
            src_sum += sl;

            let (scb, scr) = unpack_chroma_u16x2(s_packed);
            write_unchecked(&mut src_cb, SLOT, scb);
            write_unchecked(&mut src_cr, SLOT, scr);
            src_cb_sum += scb;
            src_cr_sum += scr;
        });
    });

    let src_mean = src_sum * INV_9;
    let src_cb_mean = src_cb_sum * INV_9;
    let src_cr_mean = src_cr_sum * INV_9;
    let mut luma_d = [0.0_f32; 9];
    let mut cb_d = [0.0_f32; 9];
    let mut cr_d = [0.0_f32; 9];
    unroll!(K in 0..9 => {
        write_unchecked(&mut luma_d, K, read_unchecked(&src_vals, K) - src_mean);
        write_unchecked(&mut cb_d, K, read_unchecked(&src_cb, K) - src_cb_mean);
        write_unchecked(&mut cr_d, K, read_unchecked(&src_cr, K) - src_cr_mean);
    });

    (RefPatchLuma { census, luma_d }, RefPatchChroma { cb_d, cr_d })
}

/// Evaluates pure 3x3 patch `data_cost` (Ternary Census + MRSAD + optional chroma MRSAD) against
/// preloaded luma and optional chroma reference patches from global memory.
///
/// When `HAS_CHROMA` is `false`, `ref_chroma`, `prev_chroma`, and `curr_chroma` are untouched so
/// SPIR-V DCE eliminates both chroma bindings and all 18 chroma reference floats.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "evaluates 3x3 target patch against preloaded reference across luma, census, and optional chroma"
)]
pub(super) fn eval_patch_data_cost_global<const HAS_CHROMA: bool>(
    ref_luma: &RefPatchLuma,
    ref_chroma: &RefPatchChroma,
    dir: u32,
    prev_luma: &[f32],
    prev_census: &[u32],
    curr_luma: &[f32],
    curr_census: &[u32],
    prev_chroma: &[u32],
    curr_chroma: &[u32],
    width: u32,
    height: u32,
    level_offset: u32,
    px: i32,
    py: i32,
    vx: i32,
    vy: i32,
    weight_census: f32,
    weight_mrsad: f32,
    weight_chroma: f32,
) -> f32 {
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;

    let mut census_sum = 0_u32;
    let mut dst_vals = [0.0_f32; 9];
    let mut dst_sum = 0.0_f32;

    let mut dst_cb = [0.0_f32; 9];
    let mut dst_cr = [0.0_f32; 9];
    let mut dst_cb_sum = 0.0_f32;
    let mut dst_cr_sum = 0.0_f32;

    unroll!(DY_U in 0..3 => {
        let dy = DY_U as i32 - 1;
        let ty = sclamp(py + vy + dy, 0, max_y) as u32;
        let t_row = level_offset + ty * width;

        unroll!(DX_U in 0..3 => {
            const SLOT: u32 = DY_U * 3 + DX_U;
            let dx = DX_U as i32 - 1;
            let tx = sclamp(px + vx + dx, 0, max_x) as u32;
            let t_idx = t_row + tx;
            let (dc, dl, t_packed) = if dir == 0 {
                let packed = if HAS_CHROMA {
                    read_unchecked(curr_chroma, t_idx)
                } else {
                    0
                };
                (
                    read_unchecked(curr_census, t_idx),
                    read_unchecked(curr_luma, t_idx),
                    packed,
                )
            } else {
                let packed = if HAS_CHROMA {
                    read_unchecked(prev_chroma, t_idx)
                } else {
                    0
                };
                (
                    read_unchecked(prev_census, t_idx),
                    read_unchecked(prev_luma, t_idx),
                    packed,
                )
            };
            census_sum += ternary_census_dist(read_unchecked(&ref_luma.census, SLOT), dc);
            write_unchecked(&mut dst_vals, SLOT, dl);
            dst_sum += dl;

            if HAS_CHROMA {
                let (tcb, tcr) = unpack_chroma_u16x2(t_packed);
                write_unchecked(&mut dst_cb, SLOT, tcb);
                write_unchecked(&mut dst_cr, SLOT, tcr);
                dst_cb_sum += tcb;
                dst_cr_sum += tcr;
            }
        });
    });

    let dst_mean = dst_sum * INV_9;
    let mut sad_sum = 0.0_f32;
    unroll!(K in 0..9 => {
        let ds = read_unchecked(&ref_luma.luma_d, K);
        let dd = read_unchecked(&dst_vals, K) - dst_mean;
        sad_sum += (ds - dd).abs();
    });

    let mut chroma_cost = 0.0_f32;
    if HAS_CHROMA {
        let dst_cb_mean = dst_cb_sum * INV_9;
        let dst_cr_mean = dst_cr_sum * INV_9;
        let mut c_sad = 0.0_f32;
        unroll!(K in 0..9 => {
            let d_cb = read_unchecked(&ref_chroma.cb_d, K)
                - (read_unchecked(&dst_cb, K) - dst_cb_mean);
            let d_cr = read_unchecked(&ref_chroma.cr_d, K)
                - (read_unchecked(&dst_cr, K) - dst_cr_mean);
            c_sad += d_cb.abs() + d_cr.abs();
        });
        chroma_cost = weight_chroma * (c_sad * INV_9);
    }

    let census_cost = (census_sum as f32) * INV_CENSUS_3X3;
    let mrsad_cost = sad_sum * INV_9;

    weight_census * census_cost + weight_mrsad * mrsad_cost + chroma_cost
}

/// Preloads and demeans the 3x3 luma + census reference patch from `flow_pm_init_coarse` tiles.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(super) fn load_ref_patch_tiled_luma(
    ref_luma_packed: &[u32; REF_LUMA_WORDS],
    ref_census: &[u32; REF_LEN],
    local_x: u32,
    local_y: u32,
) -> RefPatchLuma {
    let ref_cx = (local_x + 1) as i32;
    let ref_cy = (local_y + 1) as i32;

    let mut census = [0_u32; 9];
    let mut src_vals = [0.0_f32; 9];
    let mut src_sum = 0.0_f32;

    unroll!(DY_U in 0..3 => {
        let r_y = (ref_cy + DY_U as i32 - 1) as u32;
        let r_row = r_y * REF_SIDE;

        unroll!(DX_U in 0..3 => {
            const SLOT: u32 = DY_U * 3 + DX_U;
            let r_x = (ref_cx + DX_U as i32 - 1) as u32;
            let r_idx = r_row + r_x;
            write_unchecked(&mut census, SLOT, read_unchecked(ref_census, r_idx));
            let sl = unpack_tiled_luma(ref_luma_packed, REF_LUMA_ROW_WORDS, r_x, r_y);
            write_unchecked(&mut src_vals, SLOT, sl);
            src_sum += sl;
        });
    });

    let src_mean = src_sum * INV_9;
    let mut luma_d = [0.0_f32; 9];
    unroll!(K in 0..9 => {
        write_unchecked(&mut luma_d, K, read_unchecked(&src_vals, K) - src_mean);
    });

    RefPatchLuma { census, luma_d }
}

/// Preloads and demeans the 3x3 chroma reference patch from `flow_pm_init_coarse_chroma` tiles.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(super) fn load_ref_patch_tiled_chroma(
    ref_chroma: &[u32; REF_LEN],
    local_x: u32,
    local_y: u32,
) -> RefPatchChroma {
    let ref_cx = (local_x + 1) as i32;
    let ref_cy = (local_y + 1) as i32;

    let mut src_cb = [0.0_f32; 9];
    let mut src_cr = [0.0_f32; 9];
    let mut src_cb_sum = 0.0_f32;
    let mut src_cr_sum = 0.0_f32;

    unroll!(DY_U in 0..3 => {
        let r_y = (ref_cy + DY_U as i32 - 1) as u32;
        let r_row = r_y * REF_SIDE;

        unroll!(DX_U in 0..3 => {
            const SLOT: u32 = DY_U * 3 + DX_U;
            let r_x = (ref_cx + DX_U as i32 - 1) as u32;
            let (scb, scr) = unpack_chroma_u16x2(read_unchecked(ref_chroma, r_row + r_x));
            write_unchecked(&mut src_cb, SLOT, scb);
            write_unchecked(&mut src_cr, SLOT, scr);
            src_cb_sum += scb;
            src_cr_sum += scr;
        });
    });

    let src_cb_mean = src_cb_sum * INV_9;
    let src_cr_mean = src_cr_sum * INV_9;
    let mut cb_d = [0.0_f32; 9];
    let mut cr_d = [0.0_f32; 9];
    unroll!(K in 0..9 => {
        write_unchecked(&mut cb_d, K, read_unchecked(&src_cb, K) - src_cb_mean);
        write_unchecked(&mut cr_d, K, read_unchecked(&src_cr, K) - src_cr_mean);
    });

    RefPatchChroma { cb_d, cr_d }
}

/// One 3-row target column of unpacked luma and Census values for sliding `flow_pm_init_coarse`.
#[cfg_attr(
    not(target_arch = "spirv"),
    expect(dead_code, reason = "fields are read inside gpu_only coarse init helpers")
)]
#[derive(Clone, Copy)]
pub(super) struct CoarseColLuma {
    pub luma: [f32; 3],
    pub census: [u32; 3],
    pub luma_sum: f32,
}

/// One 3-row target column of unpacked chroma `(Cb, Cr)` values for sliding `flow_pm_init_coarse_chroma`.
#[cfg_attr(
    not(target_arch = "spirv"),
    expect(dead_code, reason = "fields are read inside gpu_only coarse init helpers")
)]
#[derive(Clone, Copy)]
pub(super) struct CoarseColChroma {
    pub cb: [f32; 3],
    pub cr: [f32; 3],
    pub cb_sum: f32,
    pub cr_sum: f32,
}

/// Loads one 3-row luma + Census target column at `(t_x, t_y0..t_y0+3)` from shared tiles.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(super) fn load_coarse_col_luma(
    tgt_luma_packed: &[u32; TGT_LUMA_WORDS],
    tgt_census: &[u32; TGT_LEN],
    t_x: u32,
    t_y0: u32,
) -> CoarseColLuma {
    let mut luma = [0.0_f32; 3];
    let mut census = [0_u32; 3];
    let mut luma_sum = 0.0_f32;

    unroll!(ROW in 0..3 => {
        let t_y = t_y0 + ROW;
        let dl = unpack_tiled_luma(tgt_luma_packed, TGT_LUMA_ROW_WORDS, t_x, t_y);
        let dc = read_unchecked(tgt_census, t_y * TGT_SIDE + t_x);
        write_unchecked(&mut luma, ROW, dl);
        write_unchecked(&mut census, ROW, dc);
        luma_sum += dl;
    });

    CoarseColLuma {
        luma,
        census,
        luma_sum,
    }
}

/// Loads one 3-row chroma target column at `(t_x, t_y0..t_y0+3)` from shared tiles.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(super) fn load_coarse_col_chroma(
    tgt_chroma: &[u32; TGT_LEN],
    t_x: u32,
    t_y0: u32,
) -> CoarseColChroma {
    let mut cb = [0.0_f32; 3];
    let mut cr = [0.0_f32; 3];
    let mut cb_sum = 0.0_f32;
    let mut cr_sum = 0.0_f32;

    unroll!(ROW in 0..3 => {
        let t_y = t_y0 + ROW;
        let (tcb, tcr) = unpack_chroma_u16x2(read_unchecked(tgt_chroma, t_y * TGT_SIDE + t_x));
        write_unchecked(&mut cb, ROW, tcb);
        write_unchecked(&mut cr, ROW, tcr);
        cb_sum += tcb;
        cr_sum += tcr;
    });

    CoarseColChroma {
        cb,
        cr,
        cb_sum,
        cr_sum,
    }
}

/// Evaluates pure luma 3x3 `data_cost` from three sliding target columns.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(super) fn eval_coarse_cols_luma(
    ref_luma: &RefPatchLuma,
    col0: &CoarseColLuma,
    col1: &CoarseColLuma,
    col2: &CoarseColLuma,
    weight_census: f32,
    weight_mrsad: f32,
) -> f32 {
    let dst_mean = (col0.luma_sum + col1.luma_sum + col2.luma_sum) * INV_9;
    let mut census_sum = 0_u32;
    let mut sad_sum = 0.0_f32;

    unroll!(ROW in 0..3 => {
        const S0: u32 = ROW * 3;
        const S1: u32 = ROW * 3 + 1;
        const S2: u32 = ROW * 3 + 2;

        census_sum += ternary_census_dist(read_unchecked(&ref_luma.census, S0), read_unchecked(&col0.census, ROW));
        census_sum += ternary_census_dist(read_unchecked(&ref_luma.census, S1), read_unchecked(&col1.census, ROW));
        census_sum += ternary_census_dist(read_unchecked(&ref_luma.census, S2), read_unchecked(&col2.census, ROW));

        sad_sum += (read_unchecked(&ref_luma.luma_d, S0) - (read_unchecked(&col0.luma, ROW) - dst_mean)).abs();
        sad_sum += (read_unchecked(&ref_luma.luma_d, S1) - (read_unchecked(&col1.luma, ROW) - dst_mean)).abs();
        sad_sum += (read_unchecked(&ref_luma.luma_d, S2) - (read_unchecked(&col2.luma, ROW) - dst_mean)).abs();
    });

    weight_census * ((census_sum as f32) * INV_CENSUS_3X3) + weight_mrsad * (sad_sum * INV_9)
}

/// Evaluates luma + chroma 3x3 `data_cost` from three sliding target columns.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "evaluates 3x3 luma and chroma patch cost from three sliding target columns"
)]
pub(super) fn eval_coarse_cols_chroma(
    ref_luma: &RefPatchLuma,
    ref_chroma: &RefPatchChroma,
    l0: &CoarseColLuma,
    l1: &CoarseColLuma,
    l2: &CoarseColLuma,
    c0: &CoarseColChroma,
    c1: &CoarseColChroma,
    c2: &CoarseColChroma,
    weight_census: f32,
    weight_mrsad: f32,
    weight_chroma: f32,
) -> f32 {
    let luma_cost = eval_coarse_cols_luma(ref_luma, l0, l1, l2, weight_census, weight_mrsad);
    let dst_cb_mean = (c0.cb_sum + c1.cb_sum + c2.cb_sum) * INV_9;
    let dst_cr_mean = (c0.cr_sum + c1.cr_sum + c2.cr_sum) * INV_9;
    let mut c_sad = 0.0_f32;

    unroll!(ROW in 0..3 => {
        const S0: u32 = ROW * 3;
        const S1: u32 = ROW * 3 + 1;
        const S2: u32 = ROW * 3 + 2;

        c_sad += (read_unchecked(&ref_chroma.cb_d, S0) - (read_unchecked(&c0.cb, ROW) - dst_cb_mean)).abs()
            + (read_unchecked(&ref_chroma.cr_d, S0) - (read_unchecked(&c0.cr, ROW) - dst_cr_mean)).abs();
        c_sad += (read_unchecked(&ref_chroma.cb_d, S1) - (read_unchecked(&c1.cb, ROW) - dst_cb_mean)).abs()
            + (read_unchecked(&ref_chroma.cr_d, S1) - (read_unchecked(&c1.cr, ROW) - dst_cr_mean)).abs();
        c_sad += (read_unchecked(&ref_chroma.cb_d, S2) - (read_unchecked(&c2.cb, ROW) - dst_cb_mean)).abs()
            + (read_unchecked(&ref_chroma.cr_d, S2) - (read_unchecked(&c2.cr, ROW) - dst_cr_mean)).abs();
    });

    luma_cost + weight_chroma * (c_sad * INV_9)
}
