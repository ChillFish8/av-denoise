use av_denoise_core::bench_api::gpu_io::{GpuClient, GpuError, WORD_BYTES};
use av_denoise_core::bench_api::nl4d_gpu::{
    GrainBenchFields,
    GrainBenchFrame,
    GrainBenchPlane,
    GrainBenchSaved,
    GrainMeasureBuffers,
    measure,
    persist_blocks,
    project,
    run_grain_persist,
    run_grain_persist_reduce,
    run_grain_reduce_partials,
    save_vectors,
};

use super::{HEIGHT, WIDTH, make_synthetic_frame, measure_or_report};

const STEP: u32 = 8;
const NEIGHBOURS: u32 = 4;
const RING: u32 = 5;
const SAVED_NEIGHBOUR: u32 = 2;
const SAVED_ENTRY: u32 = 1;
const CELL: u32 = 8;
const HIST_TOTAL: usize = 2 * 16 * 64;
const RECORD_LANES: usize = 47;
const PARTIAL_LANES: usize = RECORD_LANES + 1;
const STRENGTH_GROUPS: usize = 16;
const GROUPED_RECORD_LANES: usize = STRENGTH_GROUPS * RECORD_LANES;
const CHUNK_FRAMES: usize = 24;
const MEASURED_FRAME: usize = CHUNK_FRAMES - 1;
const EDGE_COUNT: usize = 65;
const PROJECTIONS: usize = 8;
const PATTERN_WORDS: usize = 2 * PROJECTIONS;
const HISTORY_ENTRY_LEN: usize = PROJECTIONS + 1;
const HISTORY_FRAMES: u32 = 9;
const PERSISTENCE_LAGS: u32 = 8;
const FRAME_RECORD_LEN: usize = 3 * PERSISTENCE_LAGS as usize;
const COLOUR_BLOCK: u32 = 16;
const COLOUR_MEAN_FIELDS: usize = 3;
const MID_LUMA: f32 = 128.0;
const MEASURE_RING: u32 = 2;

#[derive(Clone, Copy)]
struct GrainSize {
    width: u32,
    height: u32,
    label: &'static str,
}

impl GrainSize {
    fn blocks(self) -> u32 {
        self.width.div_ceil(STEP) * self.height.div_ceil(STEP)
    }

    fn cells(self) -> usize {
        ((self.width / CELL) * (self.height / CELL)) as usize
    }

    fn plane(self, chroma: bool) -> Self {
        if chroma {
            Self {
                width: self.width / 2,
                height: self.height / 2,
                label: self.label,
            }
        } else {
            self
        }
    }
}

const GRAIN_SIZES: &[GrainSize] = &[
    GrainSize {
        width: WIDTH,
        height: HEIGHT,
        label: "1080p",
    },
    GrainSize {
        width: 3840,
        height: 2160,
        label: "4k",
    },
];

pub fn run_all(gpu: &GpuClient) {
    for &size in GRAIN_SIZES {
        let label = size.label;

        let name = format!("grain_save_vectors/{label}");
        let launch = save_launch(gpu, size);
        measure_or_report(&name, gpu, launch);

        for chroma in [false, true] {
            let kind = if chroma { "chroma" } else { "luma" };
            let name = format!("grain_measure/{label}_{kind}");
            let launch = measure_launch(gpu, size, chroma);
            measure_or_report(&name, gpu, launch);
        }

        let name = format!("grain_reduce_partials/{label}");
        let launch = reduce_launch(gpu, size);
        measure_or_report(&name, gpu, launch);

        for chroma in [false, true] {
            let kind = if chroma { "chroma" } else { "luma" };
            let name = format!("grain_project/{label}_{kind}");
            let launch = project_launch(gpu, size, chroma);
            measure_or_report(&name, gpu, launch);
        }

        let name = format!("grain_persist/{label}");
        let launch = persist_launch(gpu, size);
        measure_or_report(&name, gpu, launch);

        let name = format!("grain_persist_reduce/{label}");
        let launch = persist_reduce_launch(gpu, size);
        measure_or_report(&name, gpu, launch);
    }
}

fn bench_plane(size: GrainSize, channels: u32, ring_frames: u32) -> GrainBenchPlane {
    GrainBenchPlane {
        width: size.width,
        height: size.height,
        channels,
        step: STEP,
        ring_frames,
    }
}

fn history_bytes(size: GrainSize) -> u64 {
    let entries = u64::from(HISTORY_FRAMES) * size.cells() as u64;

    entries * HISTORY_ENTRY_LEN as u64 * WORD_BYTES
}

fn save_launch(
    gpu: &GpuClient,
    size: GrainSize,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let plane = bench_plane(size, 1, RING);
    let blocks = size.blocks();
    let mv_len = (NEIGHBOURS * blocks * 2) as usize;
    let conf_len = (NEIGHBOURS * blocks) as usize;
    let mv_host: Vec<i32> = (0..mv_len as i32).map(|index| (index % 17) - 8).collect();
    let conf_host: Vec<f32> = (0..conf_len).map(|index| (index % 101) as f32 / 100.0).collect();

    let mv_field = gpu.upload_read_only(&mv_host)?;
    let confidence = gpu.upload_read_only(&conf_host)?;
    let saved_mv = gpu.alloc(u64::from(RING) * u64::from(blocks) * 2 * WORD_BYTES)?;
    let saved_conf = gpu.alloc(u64::from(RING) * u64::from(blocks) * WORD_BYTES)?;

    let launch = move |gpu: &GpuClient| {
        let fields = GrainBenchFields {
            mv_field: &mv_field,
            confidence: &confidence,
            neighbours: NEIGHBOURS,
        };
        let saved = GrainBenchSaved {
            saved_mv: &saved_mv,
            saved_conf: &saved_conf,
        };

        save_vectors(gpu, &plane, &fields, &saved, SAVED_NEIGHBOUR, SAVED_ENTRY)
    };

    Ok(launch)
}

fn measure_launch(
    gpu: &GpuClient,
    full_size: GrainSize,
    chroma: bool,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let size = full_size.plane(chroma);
    let channels = if chroma { 2 } else { 1 };
    let plane = bench_plane(size, channels, MEASURE_RING);
    let means_blocks_x = size.width.div_ceil(COLOUR_BLOCK);
    let means_blocks_y = size.height.div_ceil(COLOUR_BLOCK);

    let frame = make_synthetic_frame(size.width, size.height, channels);
    let mut ring_host = frame.clone();
    ring_host.extend_from_slice(&frame);
    let blocks = size.blocks() as usize;
    let saved_mv_host = vec![0_i32; blocks * 2 * MEASURE_RING as usize];
    let saved_conf_host = vec![1.0_f32; blocks * MEASURE_RING as usize];
    let edges_host: Vec<f32> = (0..EDGE_COUNT).map(|index| index as f32 / 64.0).collect();
    let means_len = (means_blocks_x * means_blocks_y) as usize * COLOUR_MEAN_FIELDS;
    let means_host = vec![MID_LUMA; means_len.max(1)];
    let hist_host = vec![0_u32; CHUNK_FRAMES * HIST_TOTAL];

    let input = gpu.upload_read_only(&ring_host)?;
    let output = gpu.upload_read_only(&frame)?;
    let saved_mv = gpu.upload_read_only(&saved_mv_host)?;
    let saved_conf = gpu.upload_read_only(&saved_conf_host)?;
    let edges = gpu.upload_read_only(&edges_host)?;
    let luma_means = gpu.upload_read_only(&means_host)?;
    let hist = gpu.upload(&hist_host)?;
    let partials_words = (size.cells() * PARTIAL_LANES) as u64;
    let partials = gpu.alloc(partials_words.max(1) * WORD_BYTES)?;
    let chunk = gpu.alloc(WORD_BYTES)?;
    let hist_offset = (MEASURED_FRAME * HIST_TOTAL) as u32;

    let launch = move |gpu: &GpuClient| {
        let held_means = chroma.then_some(&luma_means);
        let buffers = GrainMeasureBuffers {
            input: &input,
            output: &output,
            saved: GrainBenchSaved {
                saved_mv: &saved_mv,
                saved_conf: &saved_conf,
            },
            edges: &edges,
            luma_means: held_means,
            hist: &hist,
            partials: &partials,
            chunk: &chunk,
        };

        measure(gpu, &plane, chroma, means_blocks_x, &buffers, hist_offset)
    };

    Ok(launch)
}

fn reduce_launch(
    gpu: &GpuClient,
    size: GrainSize,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let cells = size.cells();
    let partials_host = vec![0.25_f32; cells * PARTIAL_LANES];
    let chunk_host = vec![0.0_f32; CHUNK_FRAMES * GROUPED_RECORD_LANES];
    let partials = gpu.upload_read_only(&partials_host)?;
    let chunk = gpu.upload(&chunk_host)?;
    let record_offset = (MEASURED_FRAME * GROUPED_RECORD_LANES) as u32;
    let cell_count = cells as u32;

    let launch = move |gpu: &GpuClient| {
        let partials_range = partials.whole();
        let chunk_range = chunk.whole();

        run_grain_reduce_partials(gpu, partials_range, chunk_range, record_offset, cell_count)
    };

    Ok(launch)
}

fn project_launch(
    gpu: &GpuClient,
    full_size: GrainSize,
    chroma: bool,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let size = full_size.plane(chroma);
    let channels = if chroma { 2 } else { 1 };
    let plane = bench_plane(size, channels, 1);
    let frame = make_synthetic_frame(size.width, size.height, channels);
    let patterns_host = vec![0x55AA_55AA_u32; PATTERN_WORDS];

    let input = gpu.upload_read_only(&frame)?;
    let output = gpu.upload_read_only(&frame)?;
    let patterns = gpu.upload_read_only(&patterns_host)?;
    let history = gpu.alloc(history_bytes(size))?;

    let launch = move |gpu: &GpuClient| {
        let frame = GrainBenchFrame {
            input: &input,
            output: &output,
        };

        project(gpu, &plane, chroma, &frame, &patterns, &history, 1)
    };

    Ok(launch)
}

fn persist_launch(
    gpu: &GpuClient,
    size: GrainSize,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let cells = size.cells();
    let history_len = HISTORY_FRAMES as usize * cells * HISTORY_ENTRY_LEN;
    let history_host = vec![1.0_f32; history_len];
    let record_host = vec![0.0_f32; FRAME_RECORD_LEN];
    let blocks = persist_blocks(size.width, size.height);
    let partials_len = blocks as u64 * FRAME_RECORD_LEN as u64;

    let history = gpu.upload_read_only(&history_host)?;
    let record = gpu.upload(&record_host)?;
    let partials = gpu.alloc(partials_len * WORD_BYTES)?;
    let cell_count = cells as u32;
    let now_slot = HISTORY_FRAMES - 1;

    let launch = move |gpu: &GpuClient| {
        let history_range = history.whole();
        let partials_range = partials.whole();
        let record_range = record.whole();
        run_grain_persist(
            gpu,
            history_range,
            partials_range,
            now_slot,
            cell_count,
            PERSISTENCE_LAGS,
        )?;

        run_grain_persist_reduce(gpu, partials_range, record_range, 0, blocks, PERSISTENCE_LAGS)
    };

    Ok(launch)
}

fn persist_reduce_launch(
    gpu: &GpuClient,
    size: GrainSize,
) -> Result<impl Fn(&GpuClient) -> Result<(), GpuError>, GpuError> {
    let blocks = persist_blocks(size.width, size.height);
    let partials_host = vec![1.0_f32; blocks as usize * FRAME_RECORD_LEN];
    let record_host = vec![0.0_f32; FRAME_RECORD_LEN];
    let partials = gpu.upload_read_only(&partials_host)?;
    let record = gpu.upload(&record_host)?;

    let launch = move |gpu: &GpuClient| {
        let partials_range = partials.whole();
        let record_range = record.whole();

        run_grain_persist_reduce(gpu, partials_range, record_range, 0, blocks, PERSISTENCE_LAGS)
    };

    Ok(launch)
}
