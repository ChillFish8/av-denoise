use crate::noise::scene::cells::{clip_limits, stack_lags};

#[test]
fn clip_limits_retain_valid_dark_cells_and_exclude_true_clipping() {
    assert_eq!(clip_limits(8, false), (16.0, 235.0));

    let (low, high) = clip_limits(10, false);
    let expected_low = 64.0 * 255.0 / 1023.0;
    let expected_high = 940.0 * 255.0 / 1023.0;
    assert!((low - expected_low).abs() < 1.0e-4, "10-bit low {low}");
    assert!((high - expected_high).abs() < 1.0e-4, "10-bit high {high}");

    assert_eq!(clip_limits(8, true), (0.0, 255.0));
    assert_eq!(clip_limits(10, true), (0.0, 255.0));
}

#[test]
fn stack_lags_take_the_nearest_held_lags() {
    assert_eq!(stack_lags(&[-3, -2, -1, 1, 2, 3]), vec![-2, -1, 1, 2]);
    assert_eq!(stack_lags(&[1, 2, 3, 4]), vec![1, 2, 3, 4]);
    assert_eq!(stack_lags(&[-1, 1, 2, 3, 4]), vec![-1, 1, 2, 3]);
    assert_eq!(stack_lags(&[-2, -1, 1]), vec![-2, -1, 1]);
}
