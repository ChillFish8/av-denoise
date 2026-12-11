use crate::collab::geometry::{ref_pos, refs_along};
use crate::collab::kernels::fused::{GROUP_SIZE_MASK, GROUP_USES_GRID, MEMBER_WORDS};
use crate::collab::kernels::group::{unpack_pos_host, unpack_t_host};
use crate::collab::{MAX_K, PATCH_SIZE};
use crate::noise::GRAIN_LAGS;

/// How close two candidate distances must be to count as a near tie, and how many groups may swap.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TieRule {
    /// Largest relative distance gap between swapped candidates.
    pub(crate) relative: f64,
    /// Largest fraction of groups that may show a near-tie swap.
    pub(crate) cap: f64,
}

impl TieRule {
    /// Tolerance for f32 search parity, covering 64-term f32 sum drift with headroom.
    pub(crate) const F32: Self = Self {
        relative: 1.0e-5,
        cap: 0.001,
    };

    /// Tolerance for f16 search parity, covering 8-term f16 row sum drift for both candidates.
    pub(crate) const F16: Self = Self {
        relative: 1.0 / 128.0,
        cap: 0.01,
    };
}

/// Geometry and tables needed to recompute candidate distances in f64 on the host.
pub(crate) struct SearchFixture {
    /// Frame width in pixels.
    pub(crate) width: u32,
    /// Frame height in pixels.
    pub(crate) height: u32,
    /// Channels per pixel, 1 for luma and 2 for chroma.
    pub(crate) channels: u32,
    /// Frames per temporal volume, 2 or 4.
    pub(crate) grid_frames: u32,
    /// Ring slot holding the centre frame.
    pub(crate) centre_slot: u32,
    /// Ring slot of each temporal neighbour.
    pub(crate) neighbour_slots: Vec<u32>,
    /// Luma grain autocovariance table, or `None` when grain matching is off.
    pub(crate) grain_autocov: Option<Vec<f32>>,
}

/// One group whose members differ by more than a near tie.
#[derive(Debug, Clone)]
pub(crate) struct GroupMismatch {
    /// Linear reference index in the member buffer.
    pub(crate) ref_index: usize,
    /// CubeCL group words.
    pub(crate) expected: [u32; MEMBER_WORDS as usize],
    /// rust-gpu group words.
    pub(crate) got: [u32; MEMBER_WORDS as usize],
    /// Reason the group failed near-tie classification.
    pub(crate) reason: String,
}

/// Summary of member differences across all references of one search dispatch.
#[derive(Debug, Clone)]
pub(crate) struct MemberSwapReport {
    /// Total live references compared.
    pub(crate) groups: usize,
    /// References that differed only by near-tie candidate swaps.
    pub(crate) near_ties: usize,
    /// References with unexplained differences.
    pub(crate) mismatches: Vec<GroupMismatch>,
}

/// Classifies every differing group between `expected` and `got` as either a near tie or a
/// mismatch, using f64 host distances over `ring`.
pub(crate) fn classify_member_swaps(
    ring: &[f32],
    expected: &[u32],
    got: &[u32],
    shape: &SearchFixture,
    tie: TieRule,
) -> MemberSwapReport {
    let words = MEMBER_WORDS as usize;
    assert_eq!(expected.len(), got.len(), "member buffer lengths differ");
    assert_eq!(expected.len() % words, 0, "not whole member records");

    let groups = expected.len() / words;
    let refs_x = refs_along(shape.width);
    let mut near_ties = 0_usize;
    let mut mismatches = Vec::new();

    for ref_index in 0..groups {
        let start = ref_index * words;
        let exp_slice = &expected[start..start + words];
        let got_slice = &got[start..start + words];
        if exp_slice == got_slice {
            continue;
        }

        let mut exp_arr = [0_u32; MEMBER_WORDS as usize];
        let mut got_arr = [0_u32; MEMBER_WORDS as usize];
        exp_arr.copy_from_slice(exp_slice);
        got_arr.copy_from_slice(got_slice);

        let rx = ref_pos(ref_index as u32 % refs_x, shape.width);
        let ry = ref_pos(ref_index as u32 / refs_x, shape.height);

        match check_group_swap(ring, &exp_arr, &got_arr, (rx, ry), shape, tie) {
            Ok(()) => near_ties += 1,
            Err(reason) => mismatches.push(GroupMismatch {
                ref_index,
                expected: exp_arr,
                got: got_arr,
                reason,
            }),
        }
    }

    MemberSwapReport {
        groups,
        near_ties,
        mismatches,
    }
}

/// Classifies member swaps, prints the report and asserts no mismatches and near ties within `tie`.
pub(crate) fn assert_member_parity(
    label: &str,
    ring: &[f32],
    expected: &[u32],
    got: &[u32],
    shape: &SearchFixture,
    tie: TieRule,
) -> MemberSwapReport {
    let report = classify_member_swaps(ring, expected, got, shape, tie);
    println!(
        "{label}: groups={} near_ties={} mismatches={}",
        report.groups,
        report.near_ties,
        report.mismatches.len(),
    );

    if let Some(first) = report.mismatches.first() {
        panic!(
            "{label}: {} unexpected member mismatches, first at ref {} ({}): expected {:?}, got {:?}",
            report.mismatches.len(),
            first.ref_index,
            first.reason,
            first.expected,
            first.got,
        );
    }

    let limit = tie.cap * report.groups as f64;
    assert!(
        report.near_ties as f64 <= limit,
        "{label}: {} near ties over {} groups exceeds cap {}",
        report.near_ties,
        report.groups,
        tie.cap,
    );

    report
}

/// Checks whether one group's member difference is explained by near-tie distances.
fn check_group_swap(
    ring: &[f32],
    expected: &[u32; MEMBER_WORDS as usize],
    got: &[u32; MEMBER_WORDS as usize],
    ref_xy: (u32, u32),
    shape: &SearchFixture,
    tie: TieRule,
) -> Result<(), String> {
    let exp_word = expected[MAX_K as usize];
    let got_word = got[MAX_K as usize];
    let exp_k = (exp_word & GROUP_SIZE_MASK) as usize;
    let got_k = (got_word & GROUP_SIZE_MASK) as usize;
    let exp_grid = (exp_word & GROUP_USES_GRID) != 0;
    let got_grid = (got_word & GROUP_USES_GRID) != 0;

    if exp_k != got_k {
        return Err(format!(
            "group word differs: expected {exp_word:#x}, got {got_word:#x}"
        ));
    }

    if exp_grid != got_grid {
        let grid_frames = shape.grid_frames as usize;
        let volumes = MAX_K as usize / grid_frames;
        let (grid_side, centre_side) = if exp_grid {
            (expected, got)
        } else {
            (got, expected)
        };
        let mut grid_anchors = Vec::with_capacity(volumes);
        for volume in 0..volumes {
            grid_anchors.push(grid_side[volume * grid_frames]);
        }
        let centre_anchors = &centre_side[..volumes];
        if grid_anchors == centre_anchors {
            return Err(format!(
                "group word differs with identical anchors: expected {exp_word:#x}, got {got_word:#x}"
            ));
        }

        return check_member_list(
            ring,
            &grid_anchors,
            centre_anchors,
            ref_xy,
            shape.centre_slot,
            true,
            shape,
            tie,
        );
    }

    let k_use = exp_k;
    let use_grid = exp_grid;

    if !use_grid {
        let exp_members = &expected[..k_use];
        let got_members = &got[..k_use];
        return check_member_list(
            ring,
            exp_members,
            got_members,
            ref_xy,
            shape.centre_slot,
            true,
            shape,
            tie,
        );
    }

    let grid_frames = shape.grid_frames as usize;
    let volumes = MAX_K as usize / grid_frames;

    let mut exp_anchors = Vec::with_capacity(volumes);
    let mut got_anchors = Vec::with_capacity(volumes);
    for volume in 0..volumes {
        exp_anchors.push(expected[volume * grid_frames]);
        got_anchors.push(got[volume * grid_frames]);
    }

    if exp_anchors != got_anchors {
        return check_member_list(
            ring,
            &exp_anchors,
            &got_anchors,
            ref_xy,
            shape.centre_slot,
            true,
            shape,
            tie,
        );
    }

    for volume in 0..volumes {
        let base = volume * grid_frames;
        let anchor_word = expected[base];
        let anchor_xy = unpack_pos_host(anchor_word);
        let exp_tail = &expected[base + 1..base + grid_frames];
        let got_tail = &got[base + 1..base + grid_frames];
        if exp_tail == got_tail {
            continue;
        }

        check_member_list(
            ring,
            exp_tail,
            got_tail,
            anchor_xy,
            shape.centre_slot,
            false,
            shape,
            tie,
        )?;
    }

    Ok(())
}

/// Checks whether two same-length member lists differ only by near-tie swaps.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument describes the reference patch, ring and tolerance"
)]
fn check_member_list(
    ring: &[f32],
    expected: &[u32],
    got: &[u32],
    anchor_xy: (u32, u32),
    anchor_slot: u32,
    apply_grain: bool,
    shape: &SearchFixture,
    tie: TieRule,
) -> Result<(), String> {
    let exp_dists: Vec<f64> = expected
        .iter()
        .map(|&word| member_distance_f64(ring, anchor_xy, anchor_slot, word, apply_grain, shape))
        .collect();
    let got_dists: Vec<f64> = got
        .iter()
        .map(|&word| member_distance_f64(ring, anchor_xy, anchor_slot, word, apply_grain, shape))
        .collect();
    let cut_dist = exp_dists.last().copied().unwrap_or(0.0);

    for (index, (&exp_word, &got_word)) in expected.iter().zip(got.iter()).enumerate() {
        if exp_word == got_word {
            continue;
        }

        let exp_d = exp_dists[index];
        let got_d = got_dists[index];
        let close_pair = distances_near(exp_d, got_d, tie.relative);
        let close_cut =
            distances_near(exp_d, cut_dist, tie.relative) && distances_near(got_d, cut_dist, tie.relative);

        if !(close_pair || close_cut) {
            return Err(format!(
                "slot {index}: expected {exp_word:#x} (d={exp_d:.8e}) vs got {got_word:#x} (d={got_d:.8e})"
            ));
        }
    }

    Ok(())
}

/// Whether `a` and `b` are within `relative` of their magnitude.
fn distances_near(a: f64, b: f64, relative: f64) -> bool {
    let scale = a.abs().max(b.abs()).max(1.0e-12);
    (a - b).abs() <= relative * scale
}

/// Recomputes a single member's scaled patch SSD in f64, with grain correction when `apply_grain`.
fn member_distance_f64(
    ring: &[f32],
    anchor_xy: (u32, u32),
    anchor_slot: u32,
    member_word: u32,
    apply_grain: bool,
    shape: &SearchFixture,
) -> f64 {
    let (cand_x, cand_y) = unpack_pos_host(member_word);
    let packed_t = unpack_t_host(member_word);
    let cand_slot = if packed_t == 0 {
        shape.centre_slot
    } else {
        shape.neighbour_slots[(packed_t - 1) as usize]
    };

    if apply_grain && packed_t == 0 && (cand_x, cand_y) == anchor_xy {
        return -1.0e38;
    }

    let width = shape.width as usize;
    let height = shape.height as usize;
    let channels = shape.channels as usize;
    let patch = PATCH_SIZE as usize;

    let mut ssd = 0.0_f64;
    for r in 0..patch {
        for col in 0..patch {
            let ax = anchor_xy.0 as usize + col;
            let ay = anchor_xy.1 as usize + r;
            let cx = cand_x as usize + col;
            let cy = cand_y as usize + r;
            let a_base = ((anchor_slot as usize * height + ay) * width + ax) * channels;
            let c_base = ((cand_slot as usize * height + cy) * width + cx) * channels;

            for ch in 0..channels {
                let diff = f64::from(ring[a_base + ch]) - f64::from(ring[c_base + ch]);
                ssd += diff * diff;
            }
        }
    }

    let scale = if shape.channels == 1 { 3.0_f64 } else { 1.5_f64 };
    let scored = ssd * scale;

    if !apply_grain {
        return scored;
    }

    let Some(table) = shape.grain_autocov.as_deref() else {
        return scored;
    };

    let unit = 128.0_f64 * scale;
    let zero_share = unit * f64::from(table[0]);
    let dx = (cand_x as i32 - anchor_xy.0 as i32).unsigned_abs();
    let dy = (cand_y as i32 - anchor_xy.1 as i32).unsigned_abs();
    let lagged = if dx < GRAIN_LAGS && dy < GRAIN_LAGS {
        f64::from(table[(dy * GRAIN_LAGS + dx) as usize])
    } else {
        0.0_f64
    };

    scored - zero_share + unit * lagged
}
