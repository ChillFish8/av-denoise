use av_denoise_core::bench_api::motion_pass::{PassGuideFixture, PassSearchFixture, pass_level_block};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;

use super::{HEIGHT, WIDTH, block_sync};

/// The pan between the search bench's two frames, in pixels.
const PAN: usize = 5;

/// A textured 1080p plane, moved right by `shift` pixels.
fn textured_plane(shift: usize) -> Vec<f32> {
    let mut data = Vec::with_capacity((WIDTH * HEIGHT) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let source_x = x as f32 - shift as f32;
            let coarse = (source_x * 0.05).sin() * (y as f32 * 0.03).cos();
            let fine = (source_x * 0.31).cos() * (y as f32 * 0.23).sin();
            data.push(0.5 + 0.2 * coarse + 0.05 * fine);
        }
    }

    data
}

/// Builds one motion pass level's guide from a 1080p plane, a row and a column blur pass.
pub struct PassGuideBench {
    pub client: Client,
    pub level_index: usize,
}

impl Benchmark for PassGuideBench {
    type Input = PassGuideFixture;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let plane = textured_plane(0);

        PassGuideFixture::new(&self.client, WIDTH, HEIGHT, &plane, self.level_index)
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        input.launch(&self.client);

        Ok(())
    }

    fn name(&self) -> String {
        let block = pass_level_block(self.level_index);
        format!("pass_guide/{block}")
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// Searches one motion pass level over a 1080p frame pair, seeded by the coarser levels.
pub struct PassSearchBench {
    pub client: Client,
    pub level_index: usize,
}

impl Benchmark for PassSearchBench {
    type Input = PassSearchFixture;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let centre = textured_plane(0);
        let neighbour = textured_plane(PAN);
        let built =
            PassSearchFixture::new(&self.client, WIDTH, HEIGHT, &centre, &neighbour, self.level_index);

        built.expect("pass search fixture")
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let launched = input.launch(&self.client);

        launched.map_err(|error| error.to_string())
    }

    fn name(&self) -> String {
        let block = pass_level_block(self.level_index);
        format!("pass_level_search/{block}")
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}
