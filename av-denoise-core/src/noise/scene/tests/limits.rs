use crate::noise::scene::cells::{clip_limits, stack_lags};

#[test]
fn clip_limits_follow_depth_and_range() {
    assert_eq!(clip_limits(8, false), (17.0, 234.0));

    let (low, high) = clip_limits(10, false);
    let expected_low = 68.0 * 255.0 / 1023.0;
    let expected_high = 936.0 * 255.0 / 1023.0;
    assert!((low - expected_low).abs() < 1.0e-4, "10-bit low {low}");
    assert!((high - expected_high).abs() < 1.0e-4, "10-bit high {high}");

    let full_8 = clip_limits(8, true);
    let full_10 = clip_limits(10, true);
    let expected_full_low = 255.0 / 219.0;
    let expected_full_high = 218.0 * 255.0 / 219.0;
    assert!(
        (full_8.0 - expected_full_low).abs() < 1.0e-4,
        "full low {}",
        full_8.0
    );
    assert!(
        (full_8.1 - expected_full_high).abs() < 1.0e-4,
        "full high {}",
        full_8.1
    );
    assert_eq!(full_8, full_10);
}

#[test]
fn stack_lags_take_the_nearest_held_lags() {
    assert_eq!(stack_lags(&[-3, -2, -1, 1, 2, 3]), vec![-2, -1, 1, 2]);
    assert_eq!(stack_lags(&[1, 2, 3, 4]), vec![1, 2, 3, 4]);
    assert_eq!(stack_lags(&[-1, 1, 2, 3, 4]), vec![-1, 1, 2, 3]);
    assert_eq!(stack_lags(&[-2, -1, 1]), vec![-2, -1, 1]);
}
