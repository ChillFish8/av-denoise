/// The `f32` words of one composed prediction, `m00, m01, m10, m11, tx, ty`, in luma pixels.
pub const AFFINE_WORDS: u32 = 6;

/// A gap-table entry with no pair model, which composes as no motion.
pub const NO_PAIR: u32 = u32::MAX;

/// Builds the gap table the compose models kernel reads.
///
/// `window_frames` holds the stream frame at each window position, oldest first, and `centre` is
/// the position of the centre frame. Every other position is a neighbour, in window order, with
/// `max_steps` entries listed from the centre outward. A gap is the slot of its newer frame's pair
/// in a ring of `ring_depth` slots. A gap that does not step exactly one stream frame, such as an
/// edge duplicate, and every entry past the neighbour's distance, is [NO_PAIR].
///
/// # Panics
///
/// Panics if a neighbour lies more than `max_steps` positions from the centre.
pub fn compose_gaps(window_frames: &[u32], centre: usize, max_steps: usize, ring_depth: u32) -> Vec<u32> {
    let gap_between = |older: usize| {
        let older_frame = window_frames[older];
        let newer_frame = window_frames[older + 1];
        let next_frame = older_frame.wrapping_add(1);
        if newer_frame == next_frame {
            newer_frame % ring_depth
        } else {
            NO_PAIR
        }
    };

    let neighbours = window_frames.len() - 1;
    let mut gaps = vec![NO_PAIR; neighbours * max_steps];

    let positions = (0..window_frames.len()).filter(|&position| position != centre);
    for (row, position) in positions.enumerate() {
        let distance = position.abs_diff(centre);
        assert!(
            distance <= max_steps,
            "a neighbour {distance} frames out needs more than {max_steps} steps"
        );

        let row_start = row * max_steps;
        for step in 0..distance {
            let older = if position < centre {
                centre - step - 1
            } else {
                centre + step
            };
            gaps[row_start + step] = gap_between(older);
        }
    }

    gaps
}
