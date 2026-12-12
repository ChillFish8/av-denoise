use crate::helpers::{
    plane_shuffle,
    plane_shuffle_u32,
    plane_shuffle_up,
    plane_shuffle_up_u32,
    plane_shuffle_xor,
    plane_shuffle_xor_u32,
    unroll,
};

/// The subgroup-local index of the first lane in the calling lane's 8-lane group.
///
/// Every shuffle addresses lanes relative to this, so a group never reads another group's lane.
#[inline(always)]
pub fn group_base(lane: u32) -> u32 {
    lane - (lane % 8)
}

/// Sums `partial` across the calling lane's 8-lane group and returns the sum to every lane.
///
/// The XOR masks 1, 2 and 4 are all below 8, so the shuffles stay inside the group whatever the
/// subgroup width.
#[inline(always)]
pub fn plane_ssd_reduce8(partial: f32) -> f32 {
    let mut sum = partial;
    let xor1 = plane_shuffle_xor(sum, 1);
    sum += xor1;
    let xor2 = plane_shuffle_xor(sum, 2);
    sum += xor2;
    let xor4 = plane_shuffle_xor(sum, 4);
    sum += xor4;

    sum
}

/// Inserts one candidate into the group's sorted top-8.
///
/// The eight best candidates live one per lane, ascending, with slot 0 in the group's first lane.
/// A new candidate shifts every slot it beats one lane along and drops the eighth. A tie never
/// displaces an incumbent, so on flat content the first candidate seen keeps its slot.
#[inline(always)]
pub fn shift_insert8(best_d: &mut f32, best_pos: &mut u32, distance: f32, packed: u32, sub: u32) {
    let prev_d = plane_shuffle_up(*best_d, 1);
    let prev_pos = plane_shuffle_up_u32(*best_pos, 1);

    if distance < *best_d {
        let lands_here = (sub == 0) | (distance >= prev_d);
        if lands_here {
            *best_d = distance;
            *best_pos = packed;
        } else {
            *best_d = prev_d;
            *best_pos = prev_pos;
        }
    }
}

/// [shift_insert8] with the shuffles skipped when the candidate cannot place.
///
/// `worst` holds the group's eighth-best distance and is refreshed after each insert that places.
#[inline(always)]
pub fn shift_insert8_cached(
    best_d: &mut f32,
    best_pos: &mut u32,
    worst: &mut f32,
    distance: f32,
    packed: u32,
    sub: u32,
    base: u32,
) {
    if distance < *worst {
        shift_insert8(best_d, best_pos, distance, packed, sub);
        *worst = plane_shuffle(*best_d, base + 7);
    }
}

/// Whether `(distance, packed)` ranks before `(held_d, held_pos)`.
///
/// Distances compare first and packed positions break ties toward the smaller word.
#[inline(always)]
pub fn ranks_before(distance: f32, packed: u32, held_d: f32, held_pos: u32) -> bool {
    let closer = distance < held_d;
    let same_distance = distance == held_d;
    let earlier = packed < held_pos;

    closer | (same_distance & earlier)
}

/// Inserts one candidate into the group's sorted top-8, ordered by [ranks_before].
///
/// Ties break by position, so the eight kept slots never depend on candidate visit order.
#[inline(always)]
pub fn shift_insert8_ordered(best_d: &mut f32, best_pos: &mut u32, distance: f32, packed: u32, sub: u32) {
    let prev_d = plane_shuffle_up(*best_d, 1);
    let prev_pos = plane_shuffle_up_u32(*best_pos, 1);
    let beats_slot = ranks_before(distance, packed, *best_d, *best_pos);

    if beats_slot {
        let beats_previous = ranks_before(distance, packed, prev_d, prev_pos);
        let lands_here = (sub == 0) | !beats_previous;

        if lands_here {
            *best_d = distance;
            *best_pos = packed;
        } else {
            *best_d = prev_d;
            *best_pos = prev_pos;
        }
    }
}

/// [shift_insert8_ordered] with the shuffles skipped when the candidate cannot place.
///
/// `worst_d` and `worst_pos` hold the group's eighth slot and are refreshed after each insert.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a per-lane register the search already holds"
)]
pub fn shift_insert8_ordered_cached(
    best_d: &mut f32,
    best_pos: &mut u32,
    worst_d: &mut f32,
    worst_pos: &mut u32,
    distance: f32,
    packed: u32,
    sub: u32,
    base: u32,
) {
    let places = ranks_before(distance, packed, *worst_d, *worst_pos);

    if places {
        shift_insert8_ordered(best_d, best_pos, distance, packed, sub);
        *worst_d = plane_shuffle(*best_d, base + 7);
        *worst_pos = plane_shuffle_u32(*best_pos, base + 7);
    }
}

/// Sums each of 8 per-lane partials across the group and leaves candidate `sub`'s total in lane
/// `sub`.
///
/// Partners pair up in XOR 1, 2 and 4 order like [plane_ssd_reduce8], so every total has identical
/// bits.
#[inline(always)]
pub fn scatter_sums8(partials: &[f32; 8], sub: u32) -> f32 {
    let odd_lane = (sub & 1) == 1;
    let mut pairs = [0.0_f32; 4];

    unroll!(K in 0..4 => {
        let even = partials[(2 * K) as usize];
        let odd = partials[(2 * K + 1) as usize];
        let kept = if odd_lane { odd } else { even };
        let sent = if odd_lane { even } else { odd };
        let received = plane_shuffle_xor(sent, 1);
        pairs[K as usize] = kept + received;
    });

    let upper_pair = ((sub >> 1) & 1) == 1;
    let mut quads = [0.0_f32; 2];

    unroll!(K in 0..2 => {
        let low = pairs[(2 * K) as usize];
        let high = pairs[(2 * K + 1) as usize];
        let kept = if upper_pair { high } else { low };
        let sent = if upper_pair { low } else { high };
        let received = plane_shuffle_xor(sent, 2);
        quads[K as usize] = kept + received;
    });

    let upper_quad = ((sub >> 2) & 1) == 1;
    let kept = if upper_quad { quads[1] } else { quads[0] };
    let sent = if upper_quad { quads[0] } else { quads[1] };
    let received = plane_shuffle_xor(sent, 4);

    kept + received
}

/// Whether any lane of the calling lane's 8-lane group raised `flag`, returned to every lane.
#[inline(always)]
pub fn group_any(flag: bool) -> bool {
    let mut votes = if flag { 1_u32 } else { 0_u32 };
    let xor1 = plane_shuffle_xor_u32(votes, 1);
    votes |= xor1;
    let xor2 = plane_shuffle_xor_u32(votes, 2);
    votes |= xor2;
    let xor4 = plane_shuffle_xor_u32(votes, 4);
    votes |= xor4;

    votes != 0
}
