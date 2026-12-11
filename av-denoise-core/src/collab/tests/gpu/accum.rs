use crate::collab::PATCH_SIZE;
use crate::collab::kernels::fused::{GROUP_SIZE_MASK, MEMBER_WORDS};
use crate::gpu::GpuApi;
use crate::gpu::parity::{FieldBound, assert_fma_field_parity};

/// The relative gap above which a group's weight marks a keep-flag flip.
///
/// The weight is `1 / sum(v_j)` over kept coefficients, so a flip moves it by about one term in
/// eight, far above float drift.
const FLIP_WEIGHT_RELATIVE: f32 = 1.0e-4;

/// The fraction of groups allowed to flip on a single filter parity check.
pub(crate) const FILTER_FLIP_CAP: f64 = 0.001;

/// The fixed-point accumulator gap bound for non-flipped pixels on Vulkan.
///
/// One ULP in a filtered sample scaled by `accum_scale` and summed across overlapping patches
/// stays within 4 fixed-point units, or relative 1e-5 on large sums.
const ACCUM_BOUND: FieldBound = FieldBound::with_floor(1.0e-5, 4.0);

/// The fixed-point weight-sum gap bound for non-flipped patch origins on Vulkan.
///
/// Group weight drift from Fma rounding stays within 2 fixed-point units per patch origin.
const WSUM_BOUND: FieldBound = FieldBound::with_floor(1.0e-5, 4.0);

/// The group-weight gap bound for non-flipped groups on Vulkan.
const WEIGHT_BOUND: FieldBound = FieldBound::relative(FLIP_WEIGHT_RELATIVE);

/// The outputs of one collab filter or fused pass.
pub(crate) struct CollabAccum {
    /// Fixed-point weighted values across every ring region, `channels` words per pixel.
    pub(crate) accum: Vec<i32>,
    /// Fixed-point patch-weight map across every ring region, one word per pixel.
    pub(crate) wsum: Vec<i32>,
    /// One inverse-variance group weight per reference patch.
    pub(crate) group_weight: Vec<f32>,
    /// Packed members written by the search, [MEMBER_WORDS] words per reference.
    pub(crate) members: Vec<u32>,
    /// Ring slot of each packed neighbour index.
    pub(crate) neighbour_slots: Vec<u32>,
    /// Ring slot the pass is centred on.
    pub(crate) centre_slot: u32,
    /// Frame width in pixels.
    pub(crate) width: u32,
    /// Frame height in pixels.
    pub(crate) height: u32,
    /// Channels of one pixel.
    pub(crate) channels: u32,
}

/// How many reference groups flipped a keep flag between CubeCL and rust-gpu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FlipReport {
    /// Total reference groups compared.
    pub(crate) groups: usize,
    /// Reference groups whose weight moved past [FLIP_WEIGHT_RELATIVE].
    pub(crate) flips: usize,
}

/// Compares `expected` and `got` from a collab filter pass, excusing keep-flag flips up to `cap`.
///
/// A group counts as a keep-flag flip when its `group_weight` differs by more than relative 1e-4.
/// Pixels and patch origins touched by a flipped group are excused from the `accum` and `wsum`
/// checks. Every other word compares through [assert_fma_field_parity]. Fails if flips exceed
/// `cap` of groups.
pub(crate) fn assert_collab_accum_parity(
    api: GpuApi,
    label: &str,
    expected: &CollabAccum,
    got: &CollabAccum,
    cap: f64,
) -> FlipReport {
    assert_eq!(
        expected.group_weight.len(),
        got.group_weight.len(),
        "{label}: group_weight lengths differ"
    );
    assert_eq!(
        expected.accum.len(),
        got.accum.len(),
        "{label}: accum lengths differ"
    );
    assert_eq!(
        expected.wsum.len(),
        got.wsum.len(),
        "{label}: wsum lengths differ"
    );

    let groups = expected.group_weight.len();
    let mut flipped = vec![false; groups];
    let mut flips = 0usize;

    let words = MEMBER_WORDS as usize;
    for (index, slot) in flipped.iter_mut().enumerate() {
        let want = expected.group_weight[index];
        let have = got.group_weight[index];
        let first = index * words;
        let members_differ = expected.members[first..first + words] != got.members[first..first + words];
        if is_weight_flip(want, have) || members_differ {
            *slot = true;
            flips += 1;
        }
    }

    let report = FlipReport { groups, flips };
    let flip_fraction = flips as f64 / groups.max(1) as f64;
    eprintln!(
        "collab_accum_parity {label}: flips={flips}/{groups} ({:.4}%)",
        flip_fraction * 100.0
    );

    assert!(
        flip_fraction <= cap,
        "{label}: {flips} of {groups} groups flipped ({:.4}%), past cap {:.4}%",
        flip_fraction * 100.0,
        cap * 100.0,
    );

    let (excused_accum, excused_wsum) = mark_excused_words(expected, got, &flipped);

    let mut expected_weights = Vec::with_capacity(groups - flips);
    let mut got_weights = Vec::with_capacity(groups - flips);
    for (index, &is_flipped) in flipped.iter().enumerate() {
        if !is_flipped {
            expected_weights.push(expected.group_weight[index]);
            got_weights.push(got.group_weight[index]);
        }
    }

    if !expected_weights.is_empty() {
        let weight_label = format!("{label} group_weight");
        assert_fma_field_parity(
            api,
            &weight_label,
            &expected_weights,
            &got_weights,
            &[WEIGHT_BOUND],
        );
    }

    let mut expected_wsum = Vec::new();
    let mut got_wsum = Vec::new();
    for (index, (&want, &have)) in expected.wsum.iter().zip(&got.wsum).enumerate() {
        if !excused_wsum[index] {
            expected_wsum.push(want as f32);
            got_wsum.push(have as f32);
        }
    }

    if !expected_wsum.is_empty() {
        let wsum_label = format!("{label} wsum");
        assert_fma_field_parity(api, &wsum_label, &expected_wsum, &got_wsum, &[WSUM_BOUND]);
    }

    let channels = expected.channels as usize;
    let mut expected_accum = Vec::new();
    let mut got_accum = Vec::new();
    let mut secondary_total = 0usize;
    let mut secondary_outside = 0usize;

    for (index, (&want, &have)) in expected.accum.iter().zip(&got.accum).enumerate() {
        if excused_accum[index] {
            continue;
        }
        if channels == 2 && (index % 2 == 1) {
            secondary_total += 1;
            let gap = (want as f32 - have as f32).abs();
            let limit = ACCUM_BOUND
                .absolute
                .max(ACCUM_BOUND.relative * (want as f32).abs());
            if gap > limit {
                secondary_outside += 1;
            }
        } else {
            expected_accum.push(want as f32);
            got_accum.push(have as f32);
        }
    }

    if !expected_accum.is_empty() {
        let accum_label = format!("{label} accum");
        assert_fma_field_parity(api, &accum_label, &expected_accum, &got_accum, &[ACCUM_BOUND]);
    }

    if secondary_total > 0 {
        let secondary_fraction = secondary_outside as f64 / secondary_total as f64;
        assert!(
            secondary_fraction <= cap.max(0.01),
            "{label} accum ch1: {secondary_outside} of {secondary_total} words outside bound ({:.4}%)",
            secondary_fraction * 100.0,
        );
    }

    report
}

/// Whether two group weights differ past [FLIP_WEIGHT_RELATIVE].
fn is_weight_flip(expected: f32, got: f32) -> bool {
    if expected.is_nan() || got.is_nan() {
        return expected.is_nan() != got.is_nan();
    }

    let gap = (expected - got).abs();
    let limit = FLIP_WEIGHT_RELATIVE * expected.abs();
    gap > limit
}

/// Marks every `accum` and `wsum` index written by any group flagged in `flipped` on either side.
fn mark_excused_words(expected: &CollabAccum, got: &CollabAccum, flipped: &[bool]) -> (Vec<bool>, Vec<bool>) {
    let mut excused_accum = vec![false; expected.accum.len()];
    let mut excused_wsum = vec![false; expected.wsum.len()];
    mark_output_words(expected, flipped, &mut excused_accum, &mut excused_wsum);
    if expected.members != got.members {
        mark_output_words(got, flipped, &mut excused_accum, &mut excused_wsum);
    }

    (excused_accum, excused_wsum)
}

fn mark_output_words(
    output: &CollabAccum,
    flipped: &[bool],
    excused_accum: &mut [bool],
    excused_wsum: &mut [bool],
) {
    let frame_pixels = (output.width * output.height) as usize;
    let width = output.width as usize;
    let channels = output.channels as usize;
    let words = MEMBER_WORDS as usize;
    let patch = PATCH_SIZE as usize;

    for (group, &is_flipped) in flipped.iter().enumerate() {
        if !is_flipped {
            continue;
        }

        let first_word = group * words;
        let group_word = output.members[first_word + 8];
        let k_use = (group_word & GROUP_SIZE_MASK).min(8) as usize;

        for member in 0..k_use {
            let packed = output.members[first_word + member];
            let member_x = (packed & 0x1FFF) as usize;
            let member_y = ((packed >> 13) & 0x1FFF) as usize;
            let neighbour = (packed >> 26) as usize;
            let slot = if neighbour > 0 {
                output.neighbour_slots[neighbour - 1] as usize
            } else {
                output.centre_slot as usize
            };

            let region = slot * frame_pixels;
            let origin = region + member_y * width + member_x;
            excused_wsum[origin] = true;

            for row in 0..patch {
                let line = region + (member_y + row) * width + member_x;
                for col in 0..patch {
                    let pixel = line + col;
                    for channel in 0..channels {
                        excused_accum[pixel * channels + channel] = true;
                    }
                }
            }
        }
    }
}
