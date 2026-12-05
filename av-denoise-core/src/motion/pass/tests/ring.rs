use std::ops::Range;

use crate::engine::align::StorageAlign;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::{PassRing, RingLayout, pass_lags};

#[test]
fn lags_always_reach_two() {
    assert_eq!(pass_lags(1), vec![-2, -1, 1, 2]);
    assert_eq!(pass_lags(4), vec![-4, -3, -2, -1, 1, 2, 3, 4]);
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
    let layout = RingLayout::new(&grid, &lags, depth, align);

    let vector_bytes = (grid.blocks() * 8) as usize;
    let cost_bytes = (grid.blocks() * 4) as usize;

    let mut vectors = Vec::new();
    let mut costs = Vec::new();
    let mut stats = Vec::new();
    for slot in 0..depth {
        for lag in &lags {
            let vector_start = layout.vector_offset(slot, *lag);
            let cost_start = layout.cost_offset(slot, *lag);
            let stats_start = layout.stats_offset(slot, *lag);
            assert_eq!(vector_start % 256, 0);
            assert_eq!(cost_start % 256, 0);
            assert_eq!(stats_start % 256, 0);

            vectors.push(vector_start..vector_start + vector_bytes);
            costs.push(cost_start..cost_start + cost_bytes);
            stats.push(stats_start..stats_start + 20);
        }
    }

    assert_eq!(vectors.len(), (depth as usize) * lags.len());
    assert_disjoint_and_inside(vectors, layout.vector_bytes());
    assert_disjoint_and_inside(costs, layout.cost_bytes());
    assert_disjoint_and_inside(stats, layout.stats_bytes());
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
mod gpu {
    use super::*;
    use crate::testing::test_client;

    #[test]
    fn ring_allocates_and_maps_frames_to_slots() {
        let client = test_client();
        let grid = PassGrid::for_level(64, 48, &FINE);
        let lags = pass_lags(2);
        let ring = PassRing::new(&client, grid, &lags, 3);

        assert_eq!(ring.slot(7), 1);
        assert_eq!(ring.slot(9), 0);
        let layout = ring.layout();
        let expected = 2 * layout.vector_bytes() + layout.cost_bytes() + layout.stats_bytes();
        assert_eq!(ring.memory_bytes(), expected);
        assert_eq!(ring.vector_stride() as u64 * 4, layout.vector_stride_bytes);
        assert_eq!(ring.cost_stride() as u64 * 4, layout.cost_stride_bytes);
        assert_eq!(ring.vector_offset(0, lags[0]), 0);
        assert!(ring.vector_offset(1, lags[0]) > ring.vector_offset(0, lags[1]));
    }
}
