use cubecl::prelude::*;
use cubecl::server::Handle;

use super::grid::PassGrid;
use crate::engine::align::StorageAlign;

/// The number of 4 byte words in one [PairStats].
pub(crate) const PAIR_STATS_WORDS: u64 = 5;

/// What the pass measures for one centre frame and lag.
///
/// It is stored as five 4 byte words in field order. `cut` is 1 when the pair straddles a scene cut
/// and 0 otherwise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PairStats {
    pub quick_v: f32,
    pub quick_area: f32,
    pub v: f32,
    pub area: f32,
    pub cut: u32,
}

/// The lags the pass searches, `-r..=r` without 0.
///
/// `r` is `temporal_radius`, raised to 2 because the noise reading always needs both lags either side.
pub(crate) fn pass_lags(temporal_radius: u32) -> Vec<i32> {
    let reach = temporal_radius.max(2) as i32;

    (-reach..=reach).filter(|lag| *lag != 0).collect()
}

/// Byte offsets and sizes of the ring's four buffers, one slice per centre slot and lag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RingLayout {
    lags: Vec<i32>,
    depth: u32,
    /// Bytes of one slice of vectors or offsets, two words per block.
    pub(crate) vector_stride_bytes: u64,
    pub(crate) cost_stride_bytes: u64,
    pub(crate) stats_stride_bytes: u64,
}

impl RingLayout {
    pub(crate) fn new(grid: &PassGrid, lags: &[i32], depth: u32, align: StorageAlign) -> Self {
        let word = size_of::<u32>() as u64;
        let blocks = grid.blocks();

        Self {
            lags: lags.to_vec(),
            depth,
            vector_stride_bytes: align.pad_bytes(blocks * 2 * word),
            cost_stride_bytes: align.pad_bytes(blocks * word),
            stats_stride_bytes: align.pad_bytes(PAIR_STATS_WORDS * word),
        }
    }

    /// `i32` values between slices of vectors or offsets, as `MotionCtx::mv_stride` counts them.
    pub(crate) fn vector_stride(&self) -> u32 {
        (self.vector_stride_bytes / size_of::<i32>() as u64) as u32
    }

    /// `f32` values between slices of costs.
    pub(crate) fn cost_stride(&self) -> u32 {
        (self.cost_stride_bytes / size_of::<f32>() as u64) as u32
    }

    pub(crate) fn slices(&self) -> u64 {
        u64::from(self.depth) * self.lags.len() as u64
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

    fn slice_index(&self, centre_slot: u32, lag: i32) -> u64 {
        assert!(
            centre_slot < self.depth,
            "centre slot {centre_slot} is outside the ring"
        );
        let lag_index = self
            .lags
            .iter()
            .position(|candidate| *candidate == lag)
            .unwrap_or_else(|| panic!("lag {lag} is not in the ring"));

        u64::from(centre_slot) * self.lags.len() as u64 + lag_index as u64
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
/// [PairStats]. All offsets are in bytes and respect the storage alignment.
#[derive(Debug, Clone)]
pub(crate) struct PassRing {
    pub(crate) vectors: Handle,
    pub(crate) offsets: Handle,
    pub(crate) costs: Handle,
    pub(crate) stats: Handle,
    layout: RingLayout,
}

impl PassRing {
    pub(crate) fn new(client: &Client, grid: PassGrid, lags: &[i32], depth: u32) -> Self {
        let align = StorageAlign::from_client(client);
        let layout = RingLayout::new(&grid, lags, depth, align);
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

    pub(crate) fn memory_bytes(&self) -> u64 {
        2 * self.layout.vector_bytes() + self.layout.cost_bytes() + self.layout.stats_bytes()
    }
}
