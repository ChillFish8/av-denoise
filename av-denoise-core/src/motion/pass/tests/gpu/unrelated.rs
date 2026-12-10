use cubecl::prelude::*;

use crate::gpu::parity::{
    FieldBound,
    assert_fma_field_parity,
    assert_sum_parity,
    cubecl_client,
    read_cubecl,
};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::gpu::pass::guide::GpuLevelGuide;
use crate::motion::gpu::pass::unrelated::{GpuUnrelatedInputs, GpuUnrelatedOutputs, run_unrelated_energy};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::LEVELS;
use crate::motion::pass::tests::fixtures::{GRAIN_SIGMA, add, fbm_frames, grain};
use crate::motion::pass::tests::reference::{Plane, VectorField};
use crate::motion::pass::tests::run_kernels::{
    UnrelatedRun,
    check_unrelated_energy_matches_host,
    varied_field,
};
use crate::motion::pass::unrelated::{
    UnrelatedInputs,
    UnrelatedOutputs,
    run_unrelated_energy as cubecl_unrelated_energy,
};
use crate::motion::tests::gpu::MOTION_PARITY_SIZES;
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::upload;

/// A frame smaller than one level-1 block.
const TINY_FRAME: (u32, u32) = (9, 9);

/// The pans the parity cases run, one inside the search reach and one far past the frame.
const PARITY_PANS: [(i32, i32); 2] = [(3, -2), (900, -600)];

/// How far an energy may stray from CubeCL's, about four times the largest gap seen.
const ENERGY_BOUND: [FieldBound; 1] = [FieldBound::relative(5.0e-7)];

/// The frame shapes every parity test runs, [MOTION_PARITY_SIZES] then [TINY_FRAME].
fn parity_sizes() -> Vec<(u32, u32)> {
    let mut sizes = MOTION_PARITY_SIZES.to_vec();
    sizes.push(TINY_FRAME);

    sizes
}

/// The level-1 guide of `plane` built on rust-gpu, on the GPU.
fn rust_gpu_guide(client: &GpuClient, plane: &GpuBuffer, width: u32, height: u32) -> GpuBuffer {
    let builder = GpuLevelGuide::new(client, &LEVELS[0]).expect("build the guide");
    let plane_bytes = u64::from(width * height) * WORD_BYTES;
    let scratch = client.alloc(plane_bytes).expect("allocate the guide scratch");
    let guide = client.alloc(plane_bytes).expect("allocate the guide");

    let queued = builder.run(client, plane, width, height, &scratch, &guide);
    queued.expect("the guide queues");

    guide
}

/// The energies and part energies of one field over two guides.
struct UnrelatedEnergies {
    /// Each block's unrelated energy.
    energies: Vec<f32>,
    /// The least unrelated energy over each block's parts.
    part_energies: Vec<f32>,
}

/// The guides of one unrelated energy launch, centre then neighbour.
struct GuidePair<'a> {
    /// The centre frame's guide.
    centre: &'a GpuBuffer,
    /// The neighbour frame's guide.
    neighbour: &'a GpuBuffer,
}

fn rust_gpu_energies(
    client: &GpuClient,
    guides: GuidePair,
    field: &VectorField,
    size: (u32, u32),
) -> UnrelatedEnergies {
    let (width, height) = size;
    let grid = PassGrid::for_level(width, height, &LEVELS[0]);
    let block_bytes = grid.blocks() * WORD_BYTES;
    let words: Vec<i32> = field.vectors.iter().flatten().copied().collect();
    let vectors = client.upload_read_only(&words).expect("upload the vectors");
    let energies = client.alloc(block_bytes).expect("allocate the energies");
    let part_energies = client.alloc(block_bytes).expect("allocate the part energies");

    let inputs = GpuUnrelatedInputs {
        vectors: &vectors,
        centre: guides.centre,
        neighbour: guides.neighbour,
        width,
        height,
    };
    let outputs = GpuUnrelatedOutputs {
        energies: energies.whole(),
        part_energies: part_energies.whole(),
    };
    let queued = run_unrelated_energy(client, &inputs, &LEVELS[0], &outputs);
    queued.expect("the unrelated energy queues");

    UnrelatedEnergies {
        energies: client.read(&energies).expect("read the energies"),
        part_energies: client.read(&part_energies).expect("read the part energies"),
    }
}

/// Builds the level-1 guides of a frame pair on rust-gpu and measures the unrelated energy of
/// `field` over them.
fn unrelated_on_rust_gpu(centre_frame: &Plane, neighbour_frame: &Plane, field: &VectorField) -> UnrelatedRun {
    let client = test_gpu_client();
    let width = centre_frame.width;
    let height = centre_frame.height;
    let centre_plane = client
        .upload_read_only(&centre_frame.samples)
        .expect("upload the centre");
    let neighbour_plane = client
        .upload_read_only(&neighbour_frame.samples)
        .expect("upload the neighbour");
    let centre = rust_gpu_guide(&client, &centre_plane, width, height);
    let neighbour = rust_gpu_guide(&client, &neighbour_plane, width, height);

    let guides = GuidePair {
        centre: &centre,
        neighbour: &neighbour,
    };
    let measured = rust_gpu_energies(&client, guides, field, (width, height));
    let centre_samples = client.read(&centre).expect("read the centre guide");
    let neighbour_samples = client.read(&neighbour).expect("read the neighbour guide");

    UnrelatedRun {
        centre: Plane::new(width, height, centre_samples),
        neighbour: Plane::new(width, height, neighbour_samples),
        energies: measured.energies,
        part_energies: measured.part_energies,
    }
}

#[test]
fn unrelated_energy_matches_host_on_rust_gpu() {
    check_unrelated_energy_matches_host(unrelated_on_rust_gpu);
}

fn cubecl_energies(
    client: &Client,
    centre: &Plane,
    neighbour: &Plane,
    field: &VectorField,
) -> UnrelatedEnergies {
    let (width, height) = (centre.width, centre.height);
    let grid = PassGrid::for_level(width, height, &LEVELS[0]);
    let blocks = grid.blocks() as usize;
    let words: Vec<i32> = field.vectors.iter().flatten().copied().collect();
    let vector_bytes = i32::as_bytes(&words);
    let vectors = client.create_from_slice(vector_bytes);
    let centre_guide = upload(client, &centre.samples);
    let neighbour_guide = upload(client, &neighbour.samples);
    let energies = client.empty(blocks * size_of::<f32>());
    let part_energies = client.empty(blocks * size_of::<f32>());

    let inputs = UnrelatedInputs {
        vectors: &vectors,
        centre: &centre_guide,
        neighbour: &neighbour_guide,
        width,
        height,
    };
    let outputs = UnrelatedOutputs {
        energies: &energies,
        part_energies: &part_energies,
    };
    cubecl_unrelated_energy(client, &inputs, &LEVELS[0], &outputs);

    let energy_words = read_cubecl(client, energies);
    let part_words = read_cubecl(client, part_energies);

    UnrelatedEnergies {
        energies: energy_words[..blocks].to_vec(),
        part_energies: part_words[..blocks].to_vec(),
    }
}

#[test]
fn unrelated_energy_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();

    for (width, height) in parity_sizes() {
        for (seed, pan) in PARITY_PANS.into_iter().enumerate() {
            let plates = fbm_frames(width, height, &[(0, 0), pan]);
            let centre_grain = grain(width, height, GRAIN_SIGMA, 0.0, 71);
            let neighbour_grain = grain(width, height, GRAIN_SIGMA, 0.0, 72);
            let centre = add(&plates[0], &centre_grain);
            let neighbour = add(&plates[1], &neighbour_grain);
            let grid = PassGrid::for_level(width, height, &LEVELS[0]);
            let field = varied_field(&grid, seed as i32 + 4);

            let expected = cubecl_energies(&cubecl, &centre, &neighbour, &field);
            let centre_guide = gpu.upload_read_only(&centre.samples).expect("upload the centre");
            let neighbour_guide = gpu
                .upload_read_only(&neighbour.samples)
                .expect("upload the neighbour");
            let guides = GuidePair {
                centre: &centre_guide,
                neighbour: &neighbour_guide,
            };
            let got = rust_gpu_energies(&gpu, guides, &field, (width, height));

            let label = format!("{width}x{height} pan {pan:?}");
            let energies_label = format!("{label} energies");
            assert_fma_field_parity(
                api,
                &energies_label,
                &expected.energies,
                &got.energies,
                &ENERGY_BOUND,
            );

            let parts_label = format!("{label} part energies");
            assert_sum_parity(api, &parts_label, &expected.part_energies, &got.part_energies);
        }
    }
}

/// Queues the unrelated energy of a zero field over a flat 96 by 64 pair at
/// `LEVELS[level_index]`, into outputs of `output_blocks` words.
fn queue_flat(level_index: usize, output_blocks: u64) -> Result<(), GpuError> {
    let gpu = test_gpu_client();
    let (width, height) = (96, 64);
    let grid = PassGrid::for_level(width, height, &LEVELS[0]);
    let guide = vec![0.5_f32; (width * height) as usize];
    let vectors = vec![0_i32; grid.blocks() as usize * 2];
    let guide_buffer = gpu.upload_read_only(&guide).expect("upload the guide");
    let vector_buffer = gpu.upload_read_only(&vectors).expect("upload the vectors");
    let output_bytes = output_blocks * WORD_BYTES;
    let energies = gpu.alloc(output_bytes).expect("allocate the energies");
    let part_energies = gpu.alloc(output_bytes).expect("allocate the part energies");

    let inputs = GpuUnrelatedInputs {
        vectors: &vector_buffer,
        centre: &guide_buffer,
        neighbour: &guide_buffer,
        width,
        height,
    };
    let outputs = GpuUnrelatedOutputs {
        energies: energies.whole(),
        part_energies: part_energies.whole(),
    };

    run_unrelated_energy(&gpu, &inputs, &LEVELS[level_index], &outputs)
}

#[test]
fn a_level_without_an_entry_is_refused_on_rust_gpu() {
    let queued = queue_flat(1, 1024);

    assert!(
        matches!(queued, Err(GpuError::MissingVariant { .. })),
        "production measures level 1 only, got {queued:?}"
    );
}

#[test]
fn an_energy_range_shorter_than_the_grid_is_refused_on_rust_gpu() {
    let grid = PassGrid::for_level(96, 64, &LEVELS[0]);
    let short = grid.blocks() - 1;

    let queued = queue_flat(0, short);

    assert!(
        matches!(queued, Err(GpuError::LaunchMismatch { .. })),
        "a range one word short cannot hold every block's energy, got {queued:?}"
    );
}
