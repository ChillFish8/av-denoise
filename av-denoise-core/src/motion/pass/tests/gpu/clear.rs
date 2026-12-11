use crate::engine::align::StorageAlign;
use crate::gpu::{GpuClient, GpuError};
use crate::motion::gpu::pass::PassRingBuffers;
use crate::motion::gpu::pass::clear::clear_slice;
use crate::motion::pass::constants::STATS_CUT;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::RingLayout;
use crate::motion::tests::gpu::{gpu_align, hashed_values};
use crate::testing::test_gpu_client;

/// The frames the ring reaches either side of a centre.
const RING_REACH: u32 = 2;

/// The centre slots of the ring.
const RING_DEPTH: u32 = 2;

/// The centre slot each test clears, the last so a wrong slot shows.
const SLOT: u32 = RING_DEPTH - 1;

/// The words of a pass ring, every one set.
#[derive(Debug, Clone, PartialEq)]
struct RingWords {
    /// Each fine block's whole-pixel vector, two words per block.
    vectors: Vec<i32>,
    /// Each fine block's sub-pixel offset, laid out as the vectors.
    offsets: Vec<f32>,
    /// Each fine block's match cost.
    costs: Vec<f32>,
    /// The pair stats of each centre slot and lag.
    stats: Vec<f32>,
}

impl RingWords {
    /// Distinct non-zero words in every buffer of `layout`.
    fn filled(layout: &RingLayout) -> Self {
        let word = size_of::<u32>() as u64;
        let vector_words = (layout.vector_bytes() / word) as usize;
        let cost_words = (layout.cost_bytes() / word) as usize;
        let stats_words = (layout.stats_bytes() / word) as usize;
        let vectors = (0..vector_words).map(|index| index as i32 + 1).collect();
        let offsets = hashed_values(vector_words, 0x0ff);
        let costs = hashed_values(cost_words, 0xc0a);
        let stats = hashed_values(stats_words, 0x5ad);

        Self {
            vectors,
            offsets,
            costs,
            stats,
        }
    }
}

fn ring_layout(width: u32, height: u32, align: StorageAlign) -> (PassGrid, RingLayout) {
    let fine = PassGrid::for_level(width, height, &FINE);
    let layout = RingLayout::new(&fine, RING_REACH, RING_DEPTH, align);

    (fine, layout)
}

fn rust_gpu_clear(
    client: &GpuClient,
    words: &RingWords,
    layout: &RingLayout,
    fine: &PassGrid,
    slice: u32,
) -> RingWords {
    let vectors = client.upload(&words.vectors).expect("upload the vectors");
    let offsets = client.upload(&words.offsets).expect("upload the offsets");
    let costs = client.upload(&words.costs).expect("upload the costs");
    let stats = client.upload(&words.stats).expect("upload the stats");
    let ring = PassRingBuffers {
        vectors: &vectors,
        offsets: &offsets,
        costs: &costs,
        stats: &stats,
        layout,
    };

    let queued = clear_slice(client, &ring, SLOT, slice, fine);
    queued.expect("the clear queues");

    RingWords {
        vectors: client.read(&vectors).expect("read the vectors"),
        offsets: client.read(&offsets).expect("read the offsets"),
        costs: client.read(&costs).expect("read the costs"),
        stats: client.read(&stats).expect("read the stats"),
    }
}

#[test]
fn a_cleared_slice_keeps_its_cut_word_and_the_other_slices_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (61, 37);
    let align = gpu_align(&gpu);
    let (fine, layout) = ring_layout(width, height, align);
    let words = RingWords::filled(&layout);
    let slice = 1;
    let lag = slice as i32 + 1;

    let got = rust_gpu_clear(&gpu, &words, &layout, &fine, slice);

    let mut expected = words.clone();
    let blocks = fine.blocks() as usize;
    let word = size_of::<u32>();
    let vector_start = layout.vector_offset(SLOT, lag) / word;
    let cost_start = layout.cost_offset(SLOT, lag) / word;
    let stats_start = layout.stats_offset(SLOT, lag) / word;
    expected.vectors[vector_start..vector_start + 2 * blocks].fill(0);
    expected.offsets[vector_start..vector_start + 2 * blocks].fill(0.0);
    expected.costs[cost_start..cost_start + blocks].fill(0.0);
    expected.stats[stats_start..stats_start + STATS_CUT as usize].fill(0.0);
    assert_eq!(expected, got);
}

#[test]
fn clearing_a_slot_past_the_ring_is_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let align = gpu_align(&gpu);
    let (fine, layout) = ring_layout(64, 48, align);
    let unused = gpu.dummy_buffer();
    let ring = PassRingBuffers {
        vectors: unused,
        offsets: unused,
        costs: unused,
        stats: unused,
        layout: &layout,
    };

    let queued = clear_slice(&gpu, &ring, RING_DEPTH, 0, &fine);

    assert!(
        matches!(queued, Err(GpuError::LaunchMismatch { .. })),
        "slot {RING_DEPTH} of a {RING_DEPTH} slot ring queued"
    );
}

#[test]
fn clearing_a_slice_past_the_centre_is_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let align = gpu_align(&gpu);
    let (fine, layout) = ring_layout(64, 48, align);
    let span = layout.span();
    let unused = gpu.dummy_buffer();
    let ring = PassRingBuffers {
        vectors: unused,
        offsets: unused,
        costs: unused,
        stats: unused,
        layout: &layout,
    };

    let queued = clear_slice(&gpu, &ring, SLOT, span, &fine);

    assert!(
        matches!(queued, Err(GpuError::LaunchMismatch { .. })),
        "slice {span} of a {span} slice centre queued"
    );
}
