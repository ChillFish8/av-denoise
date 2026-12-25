use std::ops::Range;

use super::fixtures::pass_lags;
use crate::engine::align::StorageAlign;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::params::PassParams;
use crate::motion::pass::ring::{RingLayout, lag_slice, window_lags};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::motion::pass::run::MotionPass;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::noise::state::resolve_cube_threads;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::testing::test_gpu_client;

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

#[test]
fn memory_bytes_sum_the_four_buffers() {
    let grid = PassGrid::for_level(100, 60, &FINE);
    let align = StorageAlign::new(256);
    let layout = RingLayout::new(&grid, 2, 5, align);
    let offset_bytes = layout.vector_bytes();
    let expected = layout.vector_bytes() + offset_bytes + layout.cost_bytes() + layout.stats_bytes();

    assert_eq!(layout.memory_bytes(), expected);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn ring_allocates_and_maps_frames_to_slots() {
    let client = test_gpu_client();
    let threads = resolve_cube_threads(&client);
    let pass =
        MotionPass::new(&client, 64, 48, 2, 3, PassParams::default(), threads).expect("pass allocates");
    let ring = pass.ring();
    let layout = ring.layout;

    assert_eq!(pass.ring_slot(7), 1);
    assert_eq!(pass.ring_slot(9), 0);
    assert_eq!(layout.vector_stride() as u64 * 4, layout.vector_stride_bytes);
    assert_eq!(layout.cost_stride() as u64 * 4, layout.confidence_stride_bytes);
    assert_eq!(layout.vector_offset(0, 1), 0);
    assert!(layout.vector_offset(1, 1) > layout.vector_offset(0, -1));
    assert_eq!(layout.vector_offset(0, 4), layout.vector_offset(0, -1));
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[test]
fn motion_pass_zeroes_offsets_on_gpu_without_staging_upload() {
    let client = test_gpu_client();
    let threads = resolve_cube_threads(&client);
    let before_transfer = client.transfer_bytes();

    let pass =
        MotionPass::new(&client, 512, 512, 4, 4, PassParams::default(), threads).expect("pass allocates");
    let after_transfer = client.transfer_bytes();
    let ring = pass.ring();
    let offset_bytes = ring.layout.vector_bytes();
    let transfer_growth = after_transfer.saturating_sub(before_transfer);

    assert!(
        transfer_growth < offset_bytes / 4,
        "transfer bytes grew by {transfer_growth} bytes, expected far less than offsets size ({offset_bytes} bytes)",
    );

    let offsets: Vec<f32> = client.read(ring.offsets).expect("read offsets");
    assert_eq!(offsets.len() as u64 * 4, offset_bytes);
    assert!(offsets.iter().all(|value| *value == 0.0));
}
