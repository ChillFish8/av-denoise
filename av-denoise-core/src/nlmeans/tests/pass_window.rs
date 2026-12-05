use crate::nlmeans::denoiser::pass_window;

#[test]
fn pass_window_shifts_inward_at_stream_edges() {
    assert_eq!(pass_window(0, 2, 8), (0, 5));
    assert_eq!(pass_window(1, 2, 8), (0, 5));
    assert_eq!(pass_window(4, 2, 8), (2, 5));
    assert_eq!(pass_window(7, 2, 8), (3, 5));
    assert_eq!(pass_window(4, 4, 8), (0, 8));
}

#[test]
fn pass_window_stops_at_the_last_frame_added() {
    assert_eq!(pass_window(1, 2, 3), (0, 3));
    assert_eq!(pass_window(5, 2, 7), (2, 5));
}
