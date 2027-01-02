use av_gpu_client::tune::CompareResult;

use crate::collab::constants::{
    GROUP_SIZE_MASK,
    GROUP_USES_GRID,
    MEMBER_WORDS,
    unpack_pos_host,
    unpack_t_host,
};
use crate::collab::geometry::{ref_pos, refs_along};
use crate::collab::{MAX_K, PATCH_SIZE};
use crate::noise::GRAIN_LAGS;

/// Float tie margin allowed when verifying reassociated f32 search member picks.
pub(crate) const SEARCH_TIE_MARGIN: f32 = 1e-5;

/// Float tie margin allowed when verifying f16 search member picks accumulated in `half2`.
pub(crate) const SEARCH_TIE_MARGIN_F16: f32 = 5e-4;

/// Returns the verification tie margin for the active search precision.
pub(crate) const fn search_tie_margin(f16_search: bool) -> f32 {
    if f16_search {
        SEARCH_TIE_MARGIN_F16
    } else {
        SEARCH_TIE_MARGIN
    }
}

/// Inputs needed to verify decoded `collab_search` member picks on the host.
pub(crate) struct SearchVerifyContext<'a> {
    /// Interleaved f32 frame ring.
    pub(crate) ring: &'a [f32],
    /// Ring slot index of each temporal neighbour.
    pub(crate) neighbour_slots: &'a [u32],
    /// Optional grain autocovariance table when grain matching is active.
    pub(crate) grain_autocov: Option<&'a [f32]>,
    /// Ring slot holding the centre frame.
    pub(crate) centre_slot: u32,
    /// Frame width in pixels.
    pub(crate) width: u32,
    /// Frame height in pixels.
    pub(crate) height: u32,
    /// Channels per pixel, 1 for luma and 2 for chroma.
    pub(crate) channels: u32,
    /// Temporal radius in frames.
    pub(crate) radius: u32,
    /// Frames per temporal volume, 2 or 4.
    pub(crate) grid_frames: u32,
    /// Whether the search scored candidates in f16 precision.
    pub(crate) f16_search: bool,
    /// Allowed distance margin above the baseline's worst picked member.
    pub(crate) tie_margin: f32,
}

/// Computes the host patch distance between `patch_a` (`(x, y, slot)`) and `patch_b`.
fn host_patch_distance(
    context: &SearchVerifyContext,
    patch_a: (u32, u32, u32),
    patch_b: (u32, u32, u32),
    apply_grain: bool,
) -> f64 {
    let (ax, ay, a_slot) = patch_a;
    let (bx, by, b_slot) = patch_b;
    let width = context.width as usize;
    let height = context.height as usize;
    let channels = context.channels as usize;
    let a_base = a_slot as usize * height;
    let b_base = b_slot as usize * height;
    let mut sum = 0.0_f64;

    for row in 0..PATCH_SIZE as usize {
        let a_row = (a_base + ay as usize + row) * width + ax as usize;
        let b_row = (b_base + by as usize + row) * width + bx as usize;

        for col in 0..PATCH_SIZE as usize {
            let a_pixel = (a_row + col) * channels;
            let b_pixel = (b_row + col) * channels;

            for ch in 0..channels {
                let a_raw = context.ring[a_pixel + ch];
                let b_raw = context.ring[b_pixel + ch];
                let (a_val, b_val) = if context.f16_search {
                    let a_half = half::f16::from_f32(a_raw).to_f32();
                    let b_half = half::f16::from_f32(b_raw).to_f32();
                    (f64::from(a_half), f64::from(b_half))
                } else {
                    (f64::from(a_raw), f64::from(b_raw))
                };
                let diff = a_val - b_val;
                sum += diff * diff;
            }
        }
    }

    let scale = if context.channels == 1 { 3.0_f64 } else { 1.5_f64 };
    let scored = sum * scale;

    if !apply_grain {
        return scored;
    }

    let Some(autocov) = context.grain_autocov else {
        return scored;
    };

    let unit = 128.0_f64 * scale;
    let zero_share = unit * f64::from(autocov[0]);
    let dx = (bx as i32 - ax as i32).unsigned_abs();
    let dy = (by as i32 - ay as i32).unsigned_abs();
    let lagged = if dx < GRAIN_LAGS && dy < GRAIN_LAGS {
        f64::from(autocov[(dy * GRAIN_LAGS + dx) as usize])
    } else {
        0.0_f64
    };

    scored - zero_share + unit * lagged
}

/// Verifies decoded `collab_search` member words against the baseline with a tie-bound SSD check.
pub(crate) fn verify_search_members(
    baseline: &[u32],
    candidate: &[u32],
    context: &SearchVerifyContext,
) -> CompareResult {
    let refs_x = refs_along(context.width);
    let refs_y = refs_along(context.height);
    let refs = (refs_x * refs_y) as usize;
    let expected_words = refs * MEMBER_WORDS as usize;

    if baseline.len() != expected_words || candidate.len() != expected_words {
        let reason = format!(
            "member buffer length mismatch: expected {expected_words}, baseline {}, candidate {}",
            baseline.len(),
            candidate.len()
        );
        return CompareResult::Fail(reason);
    }

    let max_x = context.width - PATCH_SIZE;
    let max_y = context.height - PATCH_SIZE;
    let max_t = 2 * context.radius;
    let margin = f64::from(context.tie_margin);

    for ref_idx in 0..refs {
        let off = ref_idx * MEMBER_WORDS as usize;
        let base = &baseline[off..off + MEMBER_WORDS as usize];
        let cand = &candidate[off..off + MEMBER_WORDS as usize];

        let rx = ref_pos(ref_idx as u32 % refs_x, context.width);
        let ry = ref_pos(ref_idx as u32 / refs_x, context.height);

        let cand_word = cand[MAX_K as usize];
        let cand_k = cand_word & GROUP_SIZE_MASK;
        let cand_grid = (cand_word & GROUP_USES_GRID) != 0;

        if cand_k == 0 || cand_k > MAX_K || !cand_k.is_power_of_two() {
            let reason = format!("ref {ref_idx} has invalid member count {cand_k}");
            return CompareResult::Fail(reason);
        }

        let first_pos = unpack_pos_host(cand[0]);
        let first_t = unpack_t_host(cand[0]);
        if first_pos != (rx, ry) || first_t != 0 {
            let reason = format!(
                "ref {ref_idx} member[0] is ({first_pos:?}, t={first_t}), expected (({rx}, {ry}), t=0)"
            );
            return CompareResult::Fail(reason);
        }

        let cand_len = cand_k as usize;
        for m in 0..cand_len {
            let packed = cand[m];
            let (mx, my) = unpack_pos_host(packed);
            let mt = unpack_t_host(packed);
            if mx > max_x || my > max_y || mt > max_t {
                let reason = format!(
                    "ref {ref_idx} member[{m}] out of bounds: ({mx}, {my}, t={mt}) for max ({max_x}, {max_y}, t={max_t})"
                );
                return CompareResult::Fail(reason);
            }

            if cand[..m].contains(&packed) {
                let reason = format!("ref {ref_idx} has duplicate member[{m}] = {packed:#x}");
                return CompareResult::Fail(reason);
            }
        }

        if cand == base {
            continue;
        }

        let base_word = base[MAX_K as usize];
        let base_k = base_word & GROUP_SIZE_MASK;
        let base_grid = (base_word & GROUP_USES_GRID) != 0;
        let base_len = base_k as usize;

        if !base_grid && !cand_grid {
            if cand_k != base_k {
                let reason =
                    format!("ref {ref_idx} member count mismatch: baseline {base_k}, candidate {cand_k}");
                return CompareResult::Fail(reason);
            }

            let mut base_worst = f64::NEG_INFINITY;
            for &packed in &base[1..base_len] {
                let (bx, by) = unpack_pos_host(packed);
                let dist = host_patch_distance(
                    context,
                    (rx, ry, context.centre_slot),
                    (bx, by, context.centre_slot),
                    true,
                );
                base_worst = base_worst.max(dist);
            }

            for (m, &packed) in cand[1..cand_len].iter().enumerate() {
                if base[..base_len].contains(&packed) {
                    continue;
                }

                let (cx, cy) = unpack_pos_host(packed);
                let dist = host_patch_distance(
                    context,
                    (rx, ry, context.centre_slot),
                    (cx, cy, context.centre_slot),
                    true,
                );
                if dist > base_worst + margin {
                    let excess = dist - base_worst;
                    let reason = format!(
                        "ref {ref_idx} member[{}] ({cx}, {cy}) worse than 8th best by {excess:.3e} (dist={dist:.6}, base_worst={base_worst:.6})",
                        m + 1
                    );
                    return CompareResult::Fail(reason);
                }
            }
        } else if base_grid && cand_grid {
            let grid_frames = context.grid_frames as usize;
            let volumes = MAX_K as usize / grid_frames;
            let mut base_anchor_worst = f64::NEG_INFINITY;

            for volume in 1..volumes {
                let packed = base[volume * grid_frames];
                let (bx, by) = unpack_pos_host(packed);
                let dist = host_patch_distance(
                    context,
                    (rx, ry, context.centre_slot),
                    (bx, by, context.centre_slot),
                    true,
                );
                base_anchor_worst = base_anchor_worst.max(dist);
            }

            for volume in 0..volumes {
                let first = volume * grid_frames;
                let cand_anchor = cand[first];
                let (ax, ay) = unpack_pos_host(cand_anchor);
                let anchor_t = unpack_t_host(cand_anchor);
                if anchor_t != 0 {
                    let reason = format!("ref {ref_idx} volume {volume} anchor has t={anchor_t}");
                    return CompareResult::Fail(reason);
                }

                if volume > 0 && cand_anchor != base[first] {
                    let dist = host_patch_distance(
                        context,
                        (rx, ry, context.centre_slot),
                        (ax, ay, context.centre_slot),
                        true,
                    );
                    if dist > base_anchor_worst + margin {
                        let excess = dist - base_anchor_worst;
                        let reason = format!(
                            "ref {ref_idx} volume {volume} anchor ({ax}, {ay}) worse than baseline anchors by {excess:.3e}"
                        );
                        return CompareResult::Fail(reason);
                    }
                }

                if cand_anchor == base[first] {
                    let mut base_temp_worst = f64::NEG_INFINITY;
                    for j in 1..grid_frames {
                        let packed = base[first + j];
                        let (bx, by) = unpack_pos_host(packed);
                        let bt = unpack_t_host(packed);
                        let slot = context.neighbour_slots[(bt - 1) as usize];
                        let dist = host_patch_distance(
                            context,
                            (ax, ay, context.centre_slot),
                            (bx, by, slot),
                            false,
                        );
                        base_temp_worst = base_temp_worst.max(dist);
                    }

                    for j in 1..grid_frames {
                        let packed = cand[first + j];
                        let ct = unpack_t_host(packed);
                        if ct == 0 {
                            let reason = format!("ref {ref_idx} volume {volume} temporal slot {j} has t=0");
                            return CompareResult::Fail(reason);
                        }

                        if base[first + 1..first + grid_frames].contains(&packed) {
                            continue;
                        }

                        let (cx, cy) = unpack_pos_host(packed);
                        let slot = context.neighbour_slots[(ct - 1) as usize];
                        let dist = host_patch_distance(
                            context,
                            (ax, ay, context.centre_slot),
                            (cx, cy, slot),
                            false,
                        );
                        if dist > base_temp_worst + margin {
                            let excess = dist - base_temp_worst;
                            let reason = format!(
                                "ref {ref_idx} volume {volume} temporal member ({cx}, {cy}, t={ct}) worse than baseline by {excess:.3e}"
                            );
                            return CompareResult::Fail(reason);
                        }
                    }
                } else {
                    for j in 1..grid_frames {
                        let ct = unpack_t_host(cand[first + j]);
                        if ct == 0 {
                            let reason = format!("ref {ref_idx} volume {volume} temporal slot {j} has t=0");
                            return CompareResult::Fail(reason);
                        }
                    }
                }
            }
        } else {
            let mut base_centre_worst = f64::NEG_INFINITY;
            for &packed in &base[1..base_len] {
                if unpack_t_host(packed) == 0 {
                    let (bx, by) = unpack_pos_host(packed);
                    let dist = host_patch_distance(
                        context,
                        (rx, ry, context.centre_slot),
                        (bx, by, context.centre_slot),
                        true,
                    );
                    base_centre_worst = base_centre_worst.max(dist);
                }
            }

            if base_centre_worst.is_finite() {
                for &packed in &cand[1..cand_len] {
                    if unpack_t_host(packed) == 0 && !base[..base_len].contains(&packed) {
                        let (cx, cy) = unpack_pos_host(packed);
                        let dist = host_patch_distance(
                            context,
                            (rx, ry, context.centre_slot),
                            (cx, cy, context.centre_slot),
                            true,
                        );
                        if dist > base_centre_worst + margin {
                            let excess = dist - base_centre_worst;
                            let reason = format!(
                                "ref {ref_idx} mixed grid/centre pick ({cx}, {cy}) worse than baseline by {excess:.3e}"
                            );
                            return CompareResult::Fail(reason);
                        }
                    }
                }
            }
        }
    }

    CompareResult::Pass
}
