#![cfg_attr(not(test), expect(dead_code, reason = "CubeCL legacy removed in Wave 4"))]

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::grid::PassGrid;
use crate::engine::align::StorageAlign;

/// The 4 byte words of what the pass measures for one centre frame and lag.
///
/// They are `quick_v`, `quick_area`, `v`, `area` and `cut`, in that order. `cut` is 1 when the pair
/// straddles a scene cut and 0 otherwise.
pub(crate) const PAIR_STATS_WORDS: u64 = 5;

/// The least reach of the pass, since the noise reading always needs both lags either side.
const MIN_REACH: u32 = 2;

/// How many frames either side of the centre the pass searches at `temporal_radius`.
pub(crate) const fn pass_reach(temporal_radius: u32) -> u32 {
    if temporal_radius > MIN_REACH {
        return temporal_radius;
    }

    MIN_REACH
}

/// The lags of a window of `frames` frames whose centre sits at position `centre_index`, oldest
/// first.
pub(crate) fn window_lags(centre_index: u32, frames: u32) -> Vec<i32> {
    let first = -(centre_index as i32);
    let end = frames as i32 - centre_index as i32;

    (first..end).filter(|lag| *lag != 0).collect()
}

/// The ring slice of `lag` among the `span` slices of one centre.
///
/// Lags `span + 1` apart share a slice. A window of up to `span + 1` frames never holds two such
/// lags, so each of its lags has a slice of its own.
pub(crate) fn lag_slice(lag: i32, span: u32) -> u32 {
    assert!(
        lag != 0 && lag.unsigned_abs() <= span,
        "lag {lag} is outside the ring's {span} frame span"
    );
    let period = span as i32 + 1;
    let wrapped = lag.rem_euclid(period);

    wrapped as u32 - 1
}

/// Byte offsets and sizes of the ring's four buffers, one slice per centre slot and lag.
///
/// Each centre holds `span` slices, one per lag of a window of `span + 1` frames. The window may sit
/// off centre, so a lag reaches up to `span` frames either side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RingLayout {
    /// The slices of one centre.
    span: u32,
    /// The centre slots the ring holds.
    depth: u32,
    /// Bytes of one slice of vectors or offsets, two words per block.
    pub(crate) vector_stride_bytes: u64,
    /// Bytes of one slice of costs.
    pub(crate) cost_stride_bytes: u64,
    /// Bytes of one slice of pair stats.
    pub(crate) stats_stride_bytes: u64,
}

impl RingLayout {
    /// A layout whose centres hold the lags of a window reaching `reach` frames either side, or
    /// twice that on one side.
    pub(crate) fn new(grid: &PassGrid, reach: u32, depth: u32, align: StorageAlign) -> Self {
        let word = size_of::<u32>() as u64;
        let blocks = grid.blocks();

        Self {
            span: 2 * reach,
            depth,
            vector_stride_bytes: align.pad_bytes(blocks * 2 * word),
            cost_stride_bytes: align.pad_bytes(blocks * word),
            stats_stride_bytes: align.pad_bytes(PAIR_STATS_WORDS * word),
        }
    }

    /// The slices of one centre, and the furthest lag the ring holds.
    pub(crate) fn span(&self) -> u32 {
        self.span
    }

    /// `i32` values between slices of vectors or offsets, as `MotionCtx::mv_stride` counts them.
    pub(crate) fn vector_stride(&self) -> u32 {
        (self.vector_stride_bytes / size_of::<i32>() as u64) as u32
    }

    /// `f32` values between slices of costs.
    pub(crate) fn cost_stride(&self) -> u32 {
        (self.cost_stride_bytes / size_of::<f32>() as u64) as u32
    }

    /// The centre slots the ring holds.
    pub(crate) fn depth(&self) -> u32 {
        self.depth
    }

    pub(crate) fn slices(&self) -> u64 {
        u64::from(self.depth()) * u64::from(self.span)
    }

    pub(crate) fn vector_bytes(&self) -> u64 {
        self.slices() * self.vector_stride_bytes
    }

    pub(crate) fn cost_bytes(&self) -> u64 {
        self.slices() * self.cost_stride_bytes
    }

    pub(crate) fn stats_bytes(&self) -> u64 {
        self.slices() * self.stats_stride_bytes
    }

    /// The bytes of all four buffers, with the offsets sized like the vectors.
    pub(crate) fn memory_bytes(&self) -> u64 {
        let vectors_and_offsets = 2 * self.vector_bytes();

        vectors_and_offsets + self.cost_bytes() + self.stats_bytes()
    }

    fn slice_index(&self, centre_slot: u32, lag: i32) -> u64 {
        assert!(
            centre_slot < self.depth,
            "centre slot {centre_slot} is outside the ring"
        );
        let slice = lag_slice(lag, self.span);

        u64::from(centre_slot) * u64::from(self.span) + u64::from(slice)
    }

    pub(crate) fn vector_offset(&self, centre_slot: u32, lag: i32) -> usize {
        (self.slice_index(centre_slot, lag) * self.vector_stride_bytes) as usize
    }

    pub(crate) fn cost_offset(&self, centre_slot: u32, lag: i32) -> usize {
        (self.slice_index(centre_slot, lag) * self.cost_stride_bytes) as usize
    }

    pub(crate) fn stats_offset(&self, centre_slot: u32, lag: i32) -> usize {
        (self.slice_index(centre_slot, lag) * self.stats_stride_bytes) as usize
    }
}

/// The pass's results for a window of centre frames, on the fine grid.
///
/// Each centre slot and lag holds a vector and an offset per block, a match cost per block and one
/// [PAIR_STATS_WORDS] stats words. All offsets are in bytes and respect the storage alignment.
#[derive(Debug, Clone)]
pub(crate) struct PassRing {
    pub(crate) vectors: Handle,
    pub(crate) offsets: Handle,
    pub(crate) costs: Handle,
    pub(crate) stats: Handle,
    layout: RingLayout,
}

impl PassRing {
    pub(crate) fn new(client: &Client, grid: PassGrid, reach: u32, depth: u32) -> Self {
        let align = StorageAlign::from_client(client);
        let layout = RingLayout::new(&grid, reach, depth, align);
        let vectors = client.empty(layout.vector_bytes() as usize);
        let offsets = client.empty(layout.vector_bytes() as usize);
        let costs = client.empty(layout.cost_bytes() as usize);
        let stats = client.empty(layout.stats_bytes() as usize);

        Self {
            vectors,
            offsets,
            costs,
            stats,
            layout,
        }
    }

    pub(crate) fn vector_offset(&self, centre_slot: u32, lag: i32) -> usize {
        self.layout.vector_offset(centre_slot, lag)
    }

    /// The byte offset of the sub-pixel offsets, which share the vectors' layout.
    pub(crate) fn offset_offset(&self, centre_slot: u32, lag: i32) -> usize {
        self.layout.vector_offset(centre_slot, lag)
    }

    pub(crate) fn cost_offset(&self, centre_slot: u32, lag: i32) -> usize {
        self.layout.cost_offset(centre_slot, lag)
    }

    pub(crate) fn stats_offset(&self, centre_slot: u32, lag: i32) -> usize {
        self.layout.stats_offset(centre_slot, lag)
    }

    /// `i32` values between slices of vectors or offsets.
    pub(crate) fn vector_stride(&self) -> u32 {
        self.layout.vector_stride()
    }

    /// `f32` values between slices of costs.
    pub(crate) fn cost_stride(&self) -> u32 {
        self.layout.cost_stride()
    }

    pub(crate) fn slot(&self, frame: u64) -> u32 {
        (frame % u64::from(self.layout.depth)) as u32
    }

    pub(crate) fn layout(&self) -> &RingLayout {
        &self.layout
    }
}
