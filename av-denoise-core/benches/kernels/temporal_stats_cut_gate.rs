use av_denoise_core::bench_api::noise_kernels::{nlm_temporal_stats_zero_on_cut, temporal_stats_record_len};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{BLOCK_1D, COPY_GRID_1D, HEIGHT, WIDTH, block_sync, shapes_with_channels};

/// Matches `noise::TEMPORAL_NOISE_BLOCK`.
const TEMPORAL_BLOCK: u32 = 16;
/// The motion pass stats words of one frame pair.
pub const PAIR_STATS_WORDS: u32 = 5;
/// The pair stats word holding the cut flag.
pub const CUT_WORD: u32 = 4;

/// The temporal-stats cut gate over one 1080p luma slot.
///
/// The pair stats flag a cut, so every record of the slot is zeroed.
pub struct TemporalStatsCutGateBench {
    pub client: Client,
}

#[derive(Clone)]
pub struct TemporalStatsCutGateInput {
    pub records: Handle,
    pub pair_stats: Handle,
}

/// The slot length, one temporal-stats record per block of a luma frame.
pub fn records_len() -> u32 {
    let blocks_x = WIDTH.div_ceil(TEMPORAL_BLOCK);
    let blocks_y = HEIGHT.div_ceil(TEMPORAL_BLOCK);
    let record_len = temporal_stats_record_len(1);

    blocks_x * blocks_y * record_len
}

impl Benchmark for TemporalStatsCutGateBench {
    type Input = TemporalStatsCutGateInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let records_len = records_len() as usize;
        let records = self.client.empty(records_len * size_of::<f32>());
        let pair_stats = [0u32, 0, 0, 0, 1];
        let pair_stats_bytes = u32::as_bytes(&pair_stats);
        let pair_stats = self.client.create_from_slice(pair_stats_bytes);

        TemporalStatsCutGateInput { records, pair_stats }
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        let records_len = records_len();
        let grid = records_len.div_ceil(BLOCK_1D).min(COPY_GRID_1D);
        let total_threads = grid * BLOCK_1D;

        unsafe {
            nlm_temporal_stats_zero_on_cut::launch_unchecked(
                &self.client,
                CubeCount::new_1d(grid),
                CubeDim::new_1d(BLOCK_1D),
                BufferArg::from_raw_parts(args.records.clone(), records_len as usize),
                BufferArg::from_raw_parts(args.pair_stats.clone(), PAIR_STATS_WORDS as usize),
                CUT_WORD,
                records_len,
                total_threads,
            );
        }

        Ok(())
    }

    fn name(&self) -> String {
        "nlm_temporal_stats_zero_on_cut_1080p_luma".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(1)
    }
}
