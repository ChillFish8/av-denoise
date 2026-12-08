use std::time::Duration;

use crate::gpu::timing::checked_elapsed;

#[test]
fn checked_elapsed_scales_ticks_by_the_period() {
    let elapsed = checked_elapsed(100, 130, 2.0);

    assert_eq!(elapsed, Some(Duration::from_nanos(60)));
}

#[test]
fn checked_elapsed_allows_equal_stamps() {
    let elapsed = checked_elapsed(100, 100, 1.0);

    assert_eq!(elapsed, Some(Duration::ZERO));
}

#[test]
fn checked_elapsed_rejects_an_unwritten_sample() {
    let unwritten_start = checked_elapsed(u64::MAX, 100, 1.0);
    let unwritten_end = checked_elapsed(100, u64::MAX, 1.0);

    assert_eq!(unwritten_start, None);
    assert_eq!(unwritten_end, None);
}

#[test]
fn checked_elapsed_rejects_a_zero_stamp() {
    let zero_start = checked_elapsed(0, 100, 1.0);
    let zero_end = checked_elapsed(100, 0, 1.0);

    assert_eq!(zero_start, None);
    assert_eq!(zero_end, None);
}

#[test]
fn checked_elapsed_rejects_an_end_before_its_start() {
    let elapsed = checked_elapsed(200, 100, 1.0);

    assert_eq!(elapsed, None);
}
