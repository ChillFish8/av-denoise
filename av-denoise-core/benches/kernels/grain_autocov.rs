use std::sync::Arc;

use av_denoise_core::bench_api::grain_autocov::GrainAutocov;
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;

use super::block_sync;

/// The 64-word grain autocovariance of one frame, from its band rms and luma sigma.
pub struct GrainAutocovBench {
    pub client: Client,
}

impl Benchmark for GrainAutocovBench {
    type Input = Arc<GrainAutocov>;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let autocov = GrainAutocov::new(&self.client);
        Arc::new(autocov)
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        args.queue(0);

        Ok(())
    }

    fn name(&self) -> String {
        "grain_autocov".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        vec![vec![64]]
    }
}
