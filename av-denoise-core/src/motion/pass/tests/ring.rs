use std::ops::Range;

use crate::engine::align::StorageAlign;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::{RingLayout, lag_slice, pass_reach, window_lags};

fn pass_lags(temporal_radius: u32) -> Vec<i32> {
    let reach = pass_reach(temporal_radius) as i32;
    (-reach..0).chain(1..=reach).collect()
}

#[test]
fn lags_always_reach_two() {
    assert_eq!(pass_lags(1), vec![-2, -1, 1, 2]);
    assert_eq!(pass_lags(4), vec![-4, -3, -2, -1, 1, 2, 3, 4]);
}

#[test]
fn window_lags_follow_an_off_centre_window() {
    assert_eq!(window_lags(2, 5), vec![-2, -1, 1, 2]);
    assert_eq!(window_lags(0, 5), vec![1, 2, 3, 4]);
    assert_eq!(window_lags(4, 5), vec![-4, -3, -2, -1]);
    assert_eq!(window_lags(1, 3), vec![-1, 1]);
}

#[test]
fn every_window_gives_its_lags_their_own_slices() {
    let span = 4;
    for frames in 1..=span + 1 {
        for centre_index in 0..frames {
            let lags = window_lags(centre_index, frames);
            let mut slices: Vec<u32> = lags.iter().map(|lag| lag_slice(*lag, span)).collect();
            slices.sort_unstable();
            slices.dedup();

            assert_eq!(slices.len(), lags.len(), "centre {centre_index} of {frames}");
            assert!(slices.iter().all(|slice| *slice < span));
        }
    }
}

fn assert_disjoint_and_inside(mut ranges: Vec<Range<usize>>, buffer_bytes: u64) {
    ranges.sort_by_key(|range| range.start);
    for range in &ranges {
        assert!(range.start < range.end);
        assert!(range.end as u64 <= buffer_bytes);
    }

    for pair in ranges.windows(2) {
        assert!(pair[0].end <= pair[1].start);
    }
}

#[test]
fn ring_slots_do_not_overlap() {
    let grid = PassGrid::for_level(100, 60, &FINE);
    let lags = pass_lags(3);
    let depth = 4;
    let align = StorageAlign::new(256);
    let layout = RingLayout::new(&grid, 3, depth, align);

    let vector_bytes = (grid.blocks() * 8) as usize;
    let conf_bytes = (grid.blocks() * 4) as usize;

    let mut vectors = Vec::new();
    let mut confidences = Vec::new();
    let mut stats = Vec::new();
    for slot in 0..depth {
        for lag in &lags {
            let vector_start = layout.vector_offset(slot, *lag);
            let conf_start = layout.confidence_offset(slot, *lag);
            let stats_start = layout.stats_offset(slot, *lag);
            assert_eq!(vector_start % 256, 0);
            assert_eq!(conf_start % 256, 0);
            assert_eq!(stats_start % 256, 0);

            vectors.push(vector_start..vector_start + vector_bytes);
            confidences.push(conf_start..conf_start + conf_bytes);
            stats.push(stats_start..stats_start + 20);
        }
    }

    assert_eq!(vectors.len(), (depth as usize) * lags.len());
    assert_disjoint_and_inside(vectors, layout.vector_bytes());
    assert_disjoint_and_inside(confidences, layout.confidence_bytes());
    assert_disjoint_and_inside(stats, layout.stats_bytes());
}

#[test]
fn memory_bytes_sum_the_four_buffers() {
    let grid = PassGrid::for_level(100, 60, &FINE);
    let align = StorageAlign::new(256);
    let layout = RingLayout::new(&grid, 2, 5, align);
    let offset_bytes = layout.vector_bytes();
    let expected = layout.vector_bytes() + offset_bytes + layout.confidence_bytes() + layout.stats_bytes();

    assert_eq!(layout.memory_bytes(), expected);
}
