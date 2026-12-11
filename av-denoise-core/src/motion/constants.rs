/// The threads in one block-match workgroup.
pub const BLOCK_MATCH_THREADS: u32 = 32;

/// How many horizontally adjacent candidate offsets one thread scores together.
const OFFSETS_PER_THREAD: u32 = 3;

/// The most threads [coarse_match_threads] gives one cube.
const MAX_COARSE_MATCH_THREADS: u32 = 256;

/// The threads a coarse block-match cube runs for a window `search_radius` either side.
///
/// A wide window has many more work items than [BLOCK_MATCH_THREADS] threads, so the count
/// doubles until each thread has at most two. The chosen offset is the same for any thread count.
pub const fn coarse_match_threads(search_radius: u32) -> u32 {
    let window_side = 2 * search_radius + 1;
    let groups_per_row = window_side.div_ceil(OFFSETS_PER_THREAD);
    let work_items = window_side * groups_per_row;

    let mut threads = BLOCK_MATCH_THREADS;
    while threads * 2 < work_items && threads < MAX_COARSE_MATCH_THREADS {
        threads *= 2;
    }

    threads
}
