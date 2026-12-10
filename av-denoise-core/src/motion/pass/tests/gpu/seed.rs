use crate::gpu::parity::cubecl_client;
use crate::gpu::{GpuClient, GpuError};
use crate::motion::gpu::pass::PassRingBuffers;
use crate::motion::gpu::pass::seed::extrapolate_seeds;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{FINE, LEVELS};
use crate::motion::pass::ring::RingLayout;
use crate::motion::pass::tests::reference::VectorField;
use crate::motion::pass::tests::run_kernels::{check_extrapolated_seeds_match_host, gpu_seeds, varied_field};
use crate::motion::tests::gpu::{MOTION_PARITY_SIZES, gpu_align};
use crate::testing::test_gpu_client;

/// The frames the ring reaches either side of a centre.
const RING_REACH: u32 = 2;

/// The centre slots of the ring.
const RING_DEPTH: u32 = 2;

/// The centre slot the seeds read, the last so a wrong slot shows.
const SLOT: u32 = RING_DEPTH - 1;

/// The value every ring word no lag fills holds, so a read of the wrong slice shows.
const FILLER: i32 = 4_000;

/// The value every seed word starts at.
const UNWRITTEN_SEED: i32 = -77_777;

/// The fields one extrapolation reads, at the lags nearer the centre than `lag`.
struct SeedFields<'a> {
    /// The lag whose seeds are written.
    lag: i32,
    /// The field one lag nearer the centre.
    previous: &'a VectorField,
    /// The field two lags nearer the centre, for lags past 2 either side.
    before: Option<&'a VectorField>,
}

/// Writes `field` into slice `lag` of [SLOT] in `words`.
fn place_field(words: &mut [i32], layout: &RingLayout, lag: i32, field: &VectorField) {
    let start = layout.vector_offset(SLOT, lag) / size_of::<i32>();
    let flat: Vec<i32> = field.vectors.iter().flatten().copied().collect();

    words[start..start + flat.len()].copy_from_slice(&flat);
}

/// Extrapolates the seeds of `fields` on rust-gpu from a ring holding the fields at their lags.
fn rust_gpu_seeds(client: &GpuClient, fields: &SeedFields<'_>, width: u32, height: u32) -> VectorField {
    let fine_grid = PassGrid::for_level(width, height, &FINE);
    let grid = PassGrid::for_level(width, height, &LEVELS[0]);
    let align = gpu_align(client);
    let layout = RingLayout::new(&fine_grid, RING_REACH, RING_DEPTH, align);
    let toward = fields.lag.signum();

    let ring_words = layout.vector_bytes() as usize / size_of::<i32>();
    let mut words = vec![FILLER; ring_words];
    place_field(&mut words, &layout, fields.lag - toward, fields.previous);
    if let Some(before) = fields.before {
        place_field(&mut words, &layout, fields.lag - 2 * toward, before);
    }

    let vectors = client.upload_read_only(&words).expect("upload the ring vectors");
    let unwritten = vec![UNWRITTEN_SEED; grid.blocks() as usize * 2];
    let seeds = client.upload(&unwritten).expect("upload the seeds");
    let unused = client.dummy_buffer();
    let ring = PassRingBuffers {
        vectors: &vectors,
        offsets: unused,
        costs: unused,
        stats: unused,
        layout: &layout,
    };

    let queued = extrapolate_seeds(client, &ring, SLOT, fields.lag, width, height, &seeds);
    queued.expect("the seeds queue");

    let seed_words: Vec<i32> = client.read(&seeds).expect("read the seeds");

    VectorField::from_words(grid.blocks_x, grid.blocks_y, &seed_words)
}

#[test]
fn extrapolated_seeds_match_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();

    for (width, height) in MOTION_PARITY_SIZES {
        let fine_grid = PassGrid::for_level(width, height, &FINE);
        let previous = varied_field(&fine_grid, 6);
        let before = varied_field(&fine_grid, 13);

        for lag in [2_i32, 3, -2, -3] {
            let has_before = lag.unsigned_abs() > 2;
            let before_field = has_before.then_some(&before);
            let fields = SeedFields {
                lag,
                previous: &previous,
                before: before_field,
            };

            let expected = gpu_seeds(&cubecl, &previous, before_field, width, height);
            let got = rust_gpu_seeds(&gpu, &fields, width, height);

            assert_eq!(expected, got, "{width}x{height} lag {lag}");
        }
    }
}

#[test]
fn extrapolated_seeds_match_host_on_rust_gpu() {
    check_extrapolated_seeds_match_host(seeds_with_test_client);
}

/// Extrapolates the seeds at lag 3 when `before` is given and lag 2 when it is not.
fn seeds_with_test_client(
    previous: &VectorField,
    before: Option<&VectorField>,
    width: u32,
    height: u32,
) -> VectorField {
    let gpu = test_gpu_client();
    let lag = if before.is_some() { 3 } else { 2 };
    let fields = SeedFields {
        lag,
        previous,
        before,
    };

    rust_gpu_seeds(&gpu, &fields, width, height)
}

#[test]
fn seeds_from_a_slot_past_the_ring_are_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (64, 48);
    let fine_grid = PassGrid::for_level(width, height, &FINE);
    let align = gpu_align(&gpu);
    let layout = RingLayout::new(&fine_grid, RING_REACH, RING_DEPTH, align);
    let unused = gpu.dummy_buffer();
    let ring = PassRingBuffers {
        vectors: unused,
        offsets: unused,
        costs: unused,
        stats: unused,
        layout: &layout,
    };

    let queued = extrapolate_seeds(&gpu, &ring, RING_DEPTH, 2, width, height, unused);

    assert!(
        matches!(queued, Err(GpuError::LaunchMismatch { .. })),
        "slot {RING_DEPTH} of a {RING_DEPTH} slot ring queued"
    );
}
