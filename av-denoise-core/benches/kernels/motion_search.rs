use av_denoise_core::bench_api::io::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::motion_pass::{LevelSearchData, LevelSearchRow, pass_level_count};
use av_denoise_core::bench_api::motion_pass_kernels::{BenchLevelSearch, pass_guide, run_downsample};

use super::{HEIGHT, PAN, WIDTH, grained_plane, measure_or_report};

/// The pan between the frames, which the camera and every field hold.
pub(super) const PAN_VECTOR: [i32; 2] = [PAN as i32, 0];

/// One guide pair, centre then neighbour, read back.
pub(super) struct GuidePair {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) centre: Vec<f32>,
    pub(super) neighbour: Vec<f32>,
}

pub fn run_all(gpu: &GpuClient) {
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

        let name = row.name();
        let launch = search_launch(gpu, &data);
        measure_or_report(name, gpu, launch);
    }
}

struct SearchGuides {
    levels: Vec<GuidePair>,
    coarse: GuidePair,
}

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

fn search_launch(
    gpu: &GpuClient,
    data: &LevelSearchData,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let search = BenchLevelSearch::new(gpu, data)?;

    let launch = move |gpu: &GpuClient| search.run(gpu);

    Ok(launch)
}
