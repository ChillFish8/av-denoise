use cubecl::prelude::*;

use crate::engine::align::StorageAlign;
use crate::gpu::parity::{assert_same_bits, cubecl_client, read_cubecl};
use crate::gpu::{GpuClient, GpuError};
use crate::motion::gpu::pass::PassRingBuffers;
use crate::motion::gpu::pass::clear::clear_slice;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::kernels::{CLEAR_UNITS, STATS_CUT, pass_clear_lag};
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::{PAIR_STATS_WORDS, RingLayout};
use crate::motion::pass::tests::levels::read_i32;
use crate::motion::tests::gpu::{MOTION_PARITY_SIZES, gpu_align, hashed_values, shared_align};
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::upload;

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

fn cubecl_clear(
    client: &Client,
    words: &RingWords,
    layout: &RingLayout,
    fine: &PassGrid,
    slice: u32,
) -> RingWords {
    let lag = slice as i32 + 1;
    let blocks = fine.blocks() as u32;
    let vectors = client.create_from_slice(i32::as_bytes(&words.vectors));
    let offsets = upload(client, &words.offsets);
    let costs = upload(client, &words.costs);
    let stats = upload(client, &words.stats);
    let vector_offset = layout.vector_offset(SLOT, lag) as u64;
    let cost_offset = layout.cost_offset(SLOT, lag) as u64;
    let stats_offset = layout.stats_offset(SLOT, lag) as u64;
    let vectors_view = vectors.clone().offset_start(vector_offset);
    let offsets_view = offsets.clone().offset_start(vector_offset);
    let costs_view = costs.clone().offset_start(cost_offset);
    let stats_view = stats.clone().offset_start(stats_offset);
    let groups = blocks.div_ceil(CLEAR_UNITS);
    let cubes = CubeCount::new_1d(groups);
    let dim = CubeDim::new_1d(CLEAR_UNITS);

    unsafe {
        let vectors_arg = BufferArg::from_raw_parts(vectors_view, (blocks * 2) as usize);
        let offsets_arg = BufferArg::from_raw_parts(offsets_view, (blocks * 2) as usize);
        let costs_arg = BufferArg::from_raw_parts(costs_view, blocks as usize);
        let stats_arg = BufferArg::from_raw_parts(stats_view, PAIR_STATS_WORDS as usize);

        pass_clear_lag::launch_unchecked(
            client,
            cubes,
            dim,
            vectors_arg,
            offsets_arg,
            costs_arg,
            stats_arg,
            blocks,
        );
    }

    RingWords {
        vectors: read_i32(client, &vectors),
        offsets: read_cubecl(client, offsets),
        costs: read_cubecl(client, costs),
        stats: read_cubecl(client, stats),
    }
}

#[test]
fn cleared_slices_match_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let align = shared_align(&cubecl, &gpu);

    for (width, height) in MOTION_PARITY_SIZES {
        let (fine, layout) = ring_layout(width, height, align);
        let words = RingWords::filled(&layout);

        for slice in [0, layout.span() - 1] {
            let expected = cubecl_clear(&cubecl, &words, &layout, &fine, slice);
            let got = rust_gpu_clear(&gpu, &words, &layout, &fine, slice);

            let label = format!("{width}x{height} slice {slice}");
            assert_eq!(expected.vectors, got.vectors, "{label} vectors");
            assert_same_bits(&label, &expected.offsets, &got.offsets);
            assert_same_bits(&label, &expected.costs, &got.costs);
            assert_same_bits(&label, &expected.stats, &got.stats);
        }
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
