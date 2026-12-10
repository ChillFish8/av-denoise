use av_denoise_core::bench_api::gpu_io::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::motion_pass::{
    LevelSearchData,
    LevelSearchFixture,
    LevelSearchRow,
    pass_level_count,
};
use av_denoise_core::bench_api::motion_pass_gpu::{BenchLevelSearch, pass_guide, run_downsample};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;

use super::compare_or_report;
use crate::kernels::pass_search::{PAN, grained_plane};
use crate::kernels::{HEIGHT, WIDTH, block_sync};

/// The pan between the frames, which the camera and every field hold.
pub(super) const PAN_VECTOR: [i32; 2] = [PAN as i32, 0];

/// One guide pair, centre then neighbour, read back.
pub(super) struct GuidePair {
    /// The guide's width in pixels.
    pub(super) width: u32,
    /// The guide's height in pixels.
    pub(super) height: u32,
    /// The centre frame's guide.
    pub(super) centre: Vec<f32>,
    /// The neighbour frame's guide, panned by [PAN].
    pub(super) neighbour: Vec<f32>,
}

pub fn run_all(cubecl: &Client, gpu: &GpuClient) {
    let guides = match search_guides(gpu) {
        Ok(guides) => guides,
        Err(error) => {
            println!("  pass_level_search rows: guide setup error: {error}");
            return;
        },
    };

    for row in LevelSearchRow::ALL {
        let pair = if row.on_coarse_guide() {
            &guides.coarse
        } else {
            let level_index = row.guide_level();
            &guides.levels[level_index]
        };
        let centre = pair.centre.clone();
        let neighbour = pair.neighbour.clone();
        let data = LevelSearchData::new(row, pair.width, pair.height, centre, neighbour, PAN_VECTOR);

        let bench = SearchBench {
            client: cubecl.clone(),
            data,
        };
        let launch = search_launch(gpu, &bench.data);
        compare_or_report(cubecl, &bench, gpu, launch);
    }
}

/// The guides of every level of a 1080p grained pair, and the coarse guides.
struct SearchGuides {
    /// One pair per motion pass level, coarsest first.
    levels: Vec<GuidePair>,
    /// The level-1 guides averaged down to the coarse guide.
    coarse: GuidePair,
}

/// The guides of two grained planes [PAN] pixels apart, built on rust-gpu.
fn search_guides(gpu: &GpuClient) -> Result<SearchGuides, GpuError> {
    let centre_plane = grained_plane(0, 1);
    let neighbour_plane = grained_plane(PAN, 2);
    let centre_source = gpu.upload(&centre_plane)?;
    let neighbour_source = gpu.upload(&neighbour_plane)?;

    let mut levels = Vec::with_capacity(pass_level_count());
    for level_index in 0..pass_level_count() {
        let pair = guide_pair(gpu, &centre_source, &neighbour_source, level_index)?;
        levels.push(pair);
    }

    let coarse = coarse_pair(gpu, &levels[0])?;

    Ok(SearchGuides { levels, coarse })
}

/// The guides of motion pass level `level_index` of a 1080p frame pair, read back.
pub(super) fn guide_pair(
    gpu: &GpuClient,
    centre_source: &GpuBuffer,
    neighbour_source: &GpuBuffer,
    level_index: usize,
) -> Result<GuidePair, GpuError> {
    let builder = pass_guide(gpu, level_index)?;
    let plane_bytes = u64::from(WIDTH * HEIGHT) * WORD_BYTES;
    let scratch = gpu.alloc(plane_bytes)?;
    let centre_guide = gpu.alloc(plane_bytes)?;
    let neighbour_guide = gpu.alloc(plane_bytes)?;

    builder.run(gpu, centre_source, WIDTH, HEIGHT, &scratch, &centre_guide)?;
    builder.run(gpu, neighbour_source, WIDTH, HEIGHT, &scratch, &neighbour_guide)?;

    let centre = gpu.read(&centre_guide)?;
    let neighbour = gpu.read(&neighbour_guide)?;

    Ok(GuidePair {
        width: WIDTH,
        height: HEIGHT,
        centre,
        neighbour,
    })
}

/// The coarse guides of a level-1 guide pair, read back.
fn coarse_pair(gpu: &GpuClient, first: &GuidePair) -> Result<GuidePair, GpuError> {
    let (width, height) = LevelSearchRow::Coarse.guide_dims(WIDTH, HEIGHT);
    let coarse_bytes = u64::from(width * height) * WORD_BYTES;
    let first_centre = gpu.upload(&first.centre)?;
    let first_neighbour = gpu.upload(&first.neighbour)?;
    let coarse_centre = gpu.alloc(coarse_bytes)?;
    let coarse_neighbour = gpu.alloc(coarse_bytes)?;

    run_downsample(gpu, &first_centre, WIDTH, HEIGHT, &coarse_centre)?;
    run_downsample(gpu, &first_neighbour, WIDTH, HEIGHT, &coarse_neighbour)?;

    let centre = gpu.read(&coarse_centre)?;
    let neighbour = gpu.read(&coarse_neighbour)?;

    Ok(GuidePair {
        width,
        height,
        centre,
        neighbour,
    })
}

/// The rust-gpu launch of one row, with its buffers built once.
fn search_launch(
    gpu: &GpuClient,
    data: &LevelSearchData,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let search = BenchLevelSearch::new(gpu, data)?;

    let launch = move |gpu: &GpuClient| search.run(gpu);

    Ok(launch)
}

/// One level search entry over a 1080p frame pair's guides, on CubeCL.
struct SearchBench {
    /// The CubeCL client the kernel runs on.
    client: Client,
    /// The row's inputs.
    data: LevelSearchData,
}

impl Benchmark for SearchBench {
    type Input = LevelSearchFixture;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        LevelSearchFixture::new(&self.client, &self.data)
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let launched = input.launch(&self.client);

        launched.map_err(|error| error.to_string())
    }

    fn name(&self) -> String {
        let name = self.data.row.name();

        name.to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}
