use super::probes::{
    INSERT_FORM_CACHED,
    INSERT_FORM_ORDERED,
    INSERT_FORM_ORDERED_CACHED,
    INSERT_FORM_PLAIN,
    PROBE_THREADS,
    run_divergent_shuffle,
    run_insert,
    run_scatter_sums,
    run_ssd_reduce,
    run_transpose,
    run_vote,
};
use crate::collab::kernels::plane_ops::UNFILLED_DISTANCE;

/// One `shift_insert8` test input.
struct InsertCase {
    /// Human-readable label for failure messages.
    name: &'static str,
    /// Candidate distances in feed order.
    dists: Vec<f32>,
    /// Candidate packed positions in feed order.
    posns: Vec<u32>,
}

fn insert_test_cases() -> Vec<InsertCase> {
    vec![
        InsertCase {
            name: "matches_a_host_sort",
            dists: vec![5.0, 3.0, 9.0, 1.0, 7.0, 2.0, 8.0, 4.0, 6.0, 0.5, 11.0, 10.0],
            posns: (0..12).collect(),
        },
        InsertCase {
            name: "breaks_ties_toward_the_first_seen",
            dists: vec![1.0_f32; 12],
            posns: (0..12).collect(),
        },
        InsertCase {
            name: "leaves_unfilled_slots_at_the_sentinel",
            dists: vec![3.0_f32, 1.0, 2.0],
            posns: (0..3).collect(),
        },
        InsertCase {
            name: "handles_a_descending_feed",
            dists: (0..12).rev().map(|value| value as f32).collect(),
            posns: (0..12).collect(),
        },
    ]
}

fn find_case(name: &str) -> InsertCase {
    insert_test_cases()
        .into_iter()
        .find(|case| case.name == name)
        .unwrap_or_else(|| panic!("no insert_test_cases entry named {name}"))
}

fn row_major_ties() -> (Vec<f32>, Vec<u32>) {
    let dists = vec![2.0_f32, 1.0, 1.0, 3.0, 1.0, 2.0, 1.0, 0.5, 2.0, 1.0, 1.0, 4.0];
    let posns = (0..12_u32).map(|index| index * 3).collect();

    (dists, posns)
}

fn ordering_cases() -> Vec<InsertCase> {
    let (dists, posns) = row_major_ties();
    let ties = InsertCase {
        name: "row_major_ties",
        dists,
        posns,
    };

    let mut cases = insert_test_cases();
    cases.push(ties);
    cases
}

fn visit_orders(count: usize) -> Vec<(&'static str, Vec<usize>)> {
    let reversed: Vec<usize> = (0..count).rev().collect();

    let evens = (0..count).step_by(2);
    let odds = (1..count).step_by(2);
    let interleaved: Vec<usize> = evens.chain(odds).collect();

    let mut rotated: Vec<usize> = (0..count).collect();
    let shift = count / 3;
    rotated.rotate_left(shift);

    vec![
        ("reversed", reversed),
        ("interleaved", interleaved),
        ("rotated", rotated),
    ]
}

fn reorder(case: &InsertCase, order: &[usize]) -> (Vec<f32>, Vec<u32>) {
    let dists = order.iter().map(|&index| case.dists[index]).collect();
    let posns = order.iter().map(|&index| case.posns[index]).collect();

    (dists, posns)
}

fn host_insert_first_wins(dists: &[f32], posns: &[u32]) -> (Vec<f32>, Vec<u32>) {
    let mut best_d = vec![UNFILLED_DISTANCE; 8];
    let mut best_p = vec![0_u32; 8];

    for (&distance, &position) in dists.iter().zip(posns.iter()) {
        let mut slot = 8;
        for (index, &held_d) in best_d.iter().enumerate() {
            if distance < held_d {
                slot = index;
                break;
            }
        }

        if slot < 8 {
            for shift in (slot + 1..8).rev() {
                best_d[shift] = best_d[shift - 1];
                best_p[shift] = best_p[shift - 1];
            }

            best_d[slot] = distance;
            best_p[slot] = position;
        }
    }

    (best_d, best_p)
}

fn host_insert_ordered(dists: &[f32], posns: &[u32]) -> (Vec<f32>, Vec<u32>) {
    let mut best_d = vec![UNFILLED_DISTANCE; 8];
    let mut best_p = vec![0_u32; 8];

    for (&distance, &position) in dists.iter().zip(posns.iter()) {
        let mut slot = 8;
        for index in 0..8 {
            let closer = distance < best_d[index];
            let tie_earlier = distance == best_d[index] && position < best_p[index];
            if closer || tie_earlier {
                slot = index;
                break;
            }
        }

        if slot < 8 {
            for shift in (slot + 1..8).rev() {
                best_d[shift] = best_d[shift - 1];
                best_p[shift] = best_p[shift - 1];
            }

            best_d[slot] = distance;
            best_p[slot] = position;
        }
    }

    (best_d, best_p)
}

/// Host mirror of `plane_ssd_reduce8` using the exact XOR 1, 2, 4 pairing order.
fn host_reduce8_group(group: &[f32; 8]) -> [f32; 8] {
    let mut values = *group;

    for mask in [1_usize, 2, 4] {
        let mut next = [0.0_f32; 8];
        for lane in 0..8 {
            next[lane] = values[lane] + values[lane ^ mask];
        }

        values = next;
    }

    values
}

#[test]
fn ssd_reduce8_sums_within_its_own_group_on_rust_gpu() {
    let input: Vec<f32> = (1..=8)
        .map(|value| value as f32)
        .chain((1..=8).map(|value| (value * 100) as f32))
        .collect();
    let sums = run_ssd_reduce(&input);

    for (lane, &sum) in sums.iter().take(8).enumerate() {
        assert_eq!(sum, 36.0, "lane {lane} of group 0");
    }

    for (lane, &sum) in sums.iter().enumerate().take(16).skip(8) {
        assert_eq!(sum, 3600.0, "lane {lane} of group 1");
    }
}

#[test]
fn shift_insert8_matches_a_host_sort_on_rust_gpu() {
    let case = find_case("matches_a_host_sort");
    let got = run_insert(INSERT_FORM_PLAIN, &case.dists, &case.posns);
    let mut want = case.dists.clone();
    want.sort_by(|a, b| a.partial_cmp(b).unwrap());

    assert_eq!(&got.best_d[..8], &want[..8]);
}

#[test]
fn shift_insert8_breaks_ties_toward_the_first_seen_on_rust_gpu() {
    let case = find_case("breaks_ties_toward_the_first_seen");
    let got = run_insert(INSERT_FORM_PLAIN, &case.dists, &case.posns);

    assert_eq!(&got.best_p[..8], &[0_u32, 1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn shift_insert8_leaves_unfilled_slots_at_the_sentinel_on_rust_gpu() {
    let case = find_case("leaves_unfilled_slots_at_the_sentinel");
    let got = run_insert(INSERT_FORM_PLAIN, &case.dists, &case.posns);
    assert_eq!(&got.best_d[..3], &[1.0, 2.0, 3.0]);

    for (slot, &dist) in got.best_d.iter().enumerate().take(8).skip(3) {
        assert_eq!(dist, UNFILLED_DISTANCE, "slot {slot} should be unfilled");
    }
}

#[test]
fn shift_insert8_handles_a_descending_feed_on_rust_gpu() {
    let case = find_case("handles_a_descending_feed");
    let got = run_insert(INSERT_FORM_PLAIN, &case.dists, &case.posns);

    assert_eq!(&got.best_d[..8], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
}

#[test]
fn shift_insert8_cached_matches_the_ungated_insert_on_rust_gpu() {
    for case in insert_test_cases() {
        let want = run_insert(INSERT_FORM_PLAIN, &case.dists, &case.posns);
        let got = run_insert(INSERT_FORM_CACHED, &case.dists, &case.posns);
        let eighth = want.best_d[7];

        assert_eq!(got.best_d, want.best_d, "case {}", case.name);
        assert_eq!(got.best_p, want.best_p, "case {}", case.name);
        assert!(
            got.worst_d.iter().all(|&worst| worst == eighth),
            "case {}",
            case.name
        );
    }
}

#[test]
fn the_ordered_insert_matches_first_wins_on_a_row_major_feed_on_rust_gpu() {
    let (dists, posns) = row_major_ties();
    let want = run_insert(INSERT_FORM_PLAIN, &dists, &posns);
    let got = run_insert(INSERT_FORM_ORDERED, &dists, &posns);

    assert_eq!(got.best_d, want.best_d);
    assert_eq!(got.best_p, want.best_p);
}

#[test]
fn the_ordered_insert_does_not_depend_on_visit_order_on_rust_gpu() {
    for case in ordering_cases() {
        let want = run_insert(INSERT_FORM_PLAIN, &case.dists, &case.posns);

        for (order_name, order) in visit_orders(case.dists.len()) {
            let (dists, posns) = reorder(&case, &order);
            let got = run_insert(INSERT_FORM_ORDERED, &dists, &posns);

            assert_eq!(got.best_d, want.best_d, "case {} fed {order_name}", case.name);
            assert_eq!(got.best_p, want.best_p, "case {} fed {order_name}", case.name);
        }
    }
}

#[test]
fn the_cached_ordered_insert_does_not_depend_on_visit_order_on_rust_gpu() {
    for case in ordering_cases() {
        let want = run_insert(INSERT_FORM_PLAIN, &case.dists, &case.posns);
        let eighth_d = want.best_d[7];
        let eighth_p = want.best_p[7];

        for (order_name, order) in visit_orders(case.dists.len()) {
            let (dists, posns) = reorder(&case, &order);
            let got = run_insert(INSERT_FORM_ORDERED_CACHED, &dists, &posns);

            assert_eq!(got.best_d, want.best_d, "case {} fed {order_name}", case.name);
            assert_eq!(got.best_p, want.best_p, "case {} fed {order_name}", case.name);
            assert!(
                got.worst_d.iter().all(|&distance| distance == eighth_d),
                "case {} fed {order_name}",
                case.name
            );
            assert!(
                got.worst_p.iter().all(|&position| position == eighth_p),
                "case {} fed {order_name}",
                case.name
            );
        }
    }
}

#[test]
fn the_ordered_insert_never_places_a_masked_turn_on_rust_gpu() {
    let dists = vec![1.0_f32, UNFILLED_DISTANCE, 2.0, UNFILLED_DISTANCE];
    let posns = vec![5_u32, 0, 9, 3];
    let got = run_insert(INSERT_FORM_ORDERED, &dists, &posns);

    assert_eq!(&got.best_d[..2], &[1.0, 2.0]);
    assert_eq!(&got.best_p[..2], &[5, 9]);
    assert!(
        got.best_d[2..]
            .iter()
            .all(|&distance| distance == UNFILLED_DISTANCE)
    );
    assert!(got.best_p[2..].iter().all(|&position| position == 0));
}

#[test]
fn insert_ordering_matches_host_on_rust_gpu() {
    let dists = vec![2.0_f32, 1.0, 1.0, 0.5, 1.0, 2.0, 1.0, 1.0, 0.5, 1.0, 2.0, 1.0];
    let posns = vec![40_u32, 12, 5, 99, 18, 3, 2, 11, 7, 1, 20, 9];
    let (want_first_d, want_first_p) = host_insert_first_wins(&dists, &posns);
    let (want_ordered_d, want_ordered_p) = host_insert_ordered(&dists, &posns);

    let plain = run_insert(INSERT_FORM_PLAIN, &dists, &posns);
    assert_eq!(plain.best_d, want_first_d);
    assert_eq!(plain.best_p, want_first_p);

    let cached = run_insert(INSERT_FORM_CACHED, &dists, &posns);
    assert_eq!(cached.best_d, want_first_d);
    assert_eq!(cached.best_p, want_first_p);

    let ordered = run_insert(INSERT_FORM_ORDERED, &dists, &posns);
    assert_eq!(ordered.best_d, want_ordered_d);
    assert_eq!(ordered.best_p, want_ordered_p);

    let ordered_cached = run_insert(INSERT_FORM_ORDERED_CACHED, &dists, &posns);
    assert_eq!(ordered_cached.best_d, want_ordered_d);
    assert_eq!(ordered_cached.best_p, want_ordered_p);
}

#[test]
fn transpose_does_not_bleed_between_groups_on_rust_gpu() {
    let mut input = vec![0.0_f32; 64 * 8];
    for group in 0..8_u32 {
        for sub in 0..8_u32 {
            for row in 0..8_u32 {
                let value = (row * 8 + sub) as f32 + group as f32 * 1000.0;
                input[(group * 64 + sub * 8 + row) as usize] = value;
            }
        }
    }

    let transposed = run_transpose(&input);

    for group in 0..8_u32 {
        for sub in 0..8_u32 {
            for row in 0..8_u32 {
                let want = (sub * 8 + row) as f32 + group as f32 * 1000.0;
                let got = transposed[(group * 64 + sub * 8 + row) as usize];
                assert_eq!(got, want, "group {group} lane {sub} slot {row}");
            }
        }
    }
}

#[test]
fn scatter_sums_bits_match_host_on_rust_gpu() {
    let lanes = 16_usize;
    let input: Vec<f32> = (0..lanes * 8)
        .map(|index| {
            let magnitude = 10_f32.powi((index % 7) as i32 - 3);
            let fraction = ((index * 2_654_435_761) % 1000) as f32 / 1000.0;
            magnitude * (0.5 + fraction)
        })
        .collect();

    let (scattered, reduced) = run_scatter_sums(&input, lanes);

    for lane in 0..lanes {
        assert_eq!(
            scattered[lane].to_bits(),
            reduced[lane].to_bits(),
            "scatter vs reduce lane {lane}"
        );
    }

    for group in 0..2 {
        for candidate in 0..8 {
            let mut partials = [0.0_f32; 8];
            for (sub, partial) in partials.iter_mut().enumerate() {
                let lane = group * 8 + sub;
                *partial = input[lane * 8 + candidate];
            }

            let host_totals = host_reduce8_group(&partials);
            let lane = group * 8 + candidate;
            assert_eq!(
                scattered[lane].to_bits(),
                host_totals[candidate].to_bits(),
                "host bit match group {group} candidate {candidate}"
            );
        }
    }
}

#[test]
fn group_any_votes_per_group_at_32_and_64_lanes_on_rust_gpu() {
    for lanes in [32_usize, 64] {
        let mut flags = vec![0_u32; lanes];
        flags[7] = 1;
        flags[16..24].fill(1);
        if lanes == 64 {
            flags[40] = 1;
            flags[63] = 1;
        }

        let votes = run_vote(&flags);

        for (lane, &vote) in votes.iter().enumerate() {
            let group = lane / 8;
            let raised = matches!(group, 0 | 2 | 5 | 7);
            let expected = u32::from(raised);
            assert_eq!(vote, expected, "lanes {lanes} lane {lane}");
        }
    }
}

#[test]
fn divergent_group_shuffles_match_host_on_rust_gpu() {
    let inputs: Vec<f32> = (0..PROBE_THREADS)
        .map(|lane| (lane % 8 + 1) as f32 + (lane / 8) as f32 * 0.25)
        .collect();

    let outputs = run_divergent_shuffle(&inputs);

    for group in 0..8_usize {
        let mut values = [0.0_f32; 8];
        let start = group * 8;
        values.copy_from_slice(&inputs[start..start + 8]);

        let iterations = group + 1;
        for _ in 0..iterations {
            let totals = host_reduce8_group(&values);
            for sub in 0..8 {
                values[sub] = totals[sub] * 0.125 + sub as f32;
            }
        }

        for (sub, &expected) in values.iter().enumerate() {
            let lane = start + sub;
            assert_eq!(
                outputs[lane].to_bits(),
                expected.to_bits(),
                "group {group} lane {sub}"
            );
        }
    }
}
