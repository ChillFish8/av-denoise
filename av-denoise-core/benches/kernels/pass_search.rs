use av_denoise_core::bench_api::motion_pass::{
    PassCutFixture,
    PassCutKind,
    PassDownsampleFixture,
    PassFineFixture,
    PassFineKind,
    PassGuideFixture,
    PassSearchFixture,
    PassSearchLevel,
    PassStatsFixture,
    PassStatsKind,
    pass_level_block,
};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;

use super::{HEIGHT, WIDTH, block_sync};

/// The pan between the search bench's two frames, in pixels.
pub const PAN: usize = 5;

/// The spread of the stats bench's grain, 8 code values in 8 bits.
const GRAIN_SPREAD: f32 = 8.0 / 255.0;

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

/// [textured_plane] with fresh uniform grain of 8 code values, drawn from `seed`.
pub fn grained_plane(shift: usize, seed: u32) -> Vec<f32> {
    let plane = textured_plane(shift);

    plane
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let seed_mix = seed.wrapping_mul(0x9E37_79B9);
            let keyed = index as u32 ^ seed_mix;
            let mixed = keyed.wrapping_mul(2_654_435_761);
            let unit = mixed as f32 / u32::MAX as f32 - 0.5;
            value + unit * GRAIN_SPREAD
        })
        .collect()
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

/// Averages a 1080p level-1 guide down to the coarse level's guide.
pub struct PassDownsampleBench {
    pub client: Client,
}

impl Benchmark for PassDownsampleBench {
    type Input = PassDownsampleFixture;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let plane = textured_plane(0);

        PassDownsampleFixture::new(&self.client, WIDTH, HEIGHT, &plane)
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        input.launch(&self.client);

        Ok(())
    }

    fn name(&self) -> String {
        "pass_downsample".to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// Searches one motion pass level over a 1080p frame pair, seeded by the coarser levels.
pub struct PassSearchBench {
    pub client: Client,
    pub level: PassSearchLevel,
}

impl Benchmark for PassSearchBench {
    type Input = PassSearchFixture;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let centre = textured_plane(0);
        let neighbour = textured_plane(PAN);
        let built = PassSearchFixture::new(&self.client, WIDTH, HEIGHT, &centre, &neighbour, self.level);

        built.expect("pass search fixture")
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let launched = input.launch(&self.client);

        launched.map_err(|error| error.to_string())
    }

    fn name(&self) -> String {
        match self.level {
            PassSearchLevel::Coarse => "pass_level_search/coarse".to_string(),
            PassSearchLevel::Level(index) => {
                let block = pass_level_block(index);
                format!("pass_level_search/{block}")
            },
        }
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// Measures one pair's grain stats over a 1080p frame pair.
pub struct PassStatsBench {
    pub client: Client,
    pub kind: PassStatsKind,
}

impl Benchmark for PassStatsBench {
    type Input = PassStatsFixture;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let centre = grained_plane(0, 1);
        let neighbour = grained_plane(PAN, 2);
        let vector = [PAN as i32, 0];

        PassStatsFixture::new(
            &self.client,
            WIDTH,
            HEIGHT,
            &centre,
            &neighbour,
            vector,
            self.kind,
        )
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let launched = input.launch(&self.client);

        launched.map_err(|error| error.to_string())
    }

    fn name(&self) -> String {
        let label = match self.kind {
            PassStatsKind::Quick => "quick",
            PassStatsKind::Level3 => "level3",
        };

        format!("pass_stats/{label}")
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// Runs one fine level kernel over a 1080p frame pair, seeded by the three levels.
pub struct PassFineBench {
    pub client: Client,
    pub kind: PassFineKind,
}

impl Benchmark for PassFineBench {
    type Input = PassFineFixture;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let centre = grained_plane(0, 1);
        let neighbour = grained_plane(PAN, 2);
        let built = PassFineFixture::new(&self.client, WIDTH, HEIGHT, &centre, &neighbour, self.kind);

        built.expect("pass fine fixture")
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let launched = input.launch(&self.client);

        launched.map_err(|error| error.to_string())
    }

    fn name(&self) -> String {
        let name = match self.kind {
            PassFineKind::Recalculate => "pass_recalculate",
            PassFineKind::Subpixel => "pass_subpixel",
        };

        name.to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}

/// Runs one cut kernel over a 1080p frame pair's level-1 field.
pub struct PassCutBench {
    pub client: Client,
    pub kind: PassCutKind,
}

impl Benchmark for PassCutBench {
    type Input = PassCutFixture;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let centre = grained_plane(0, 1);
        let neighbour = grained_plane(PAN, 2);
        let built = PassCutFixture::new(&self.client, WIDTH, HEIGHT, &centre, &neighbour, self.kind);

        built.expect("pass cut fixture")
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        input.launch(&self.client);

        Ok(())
    }

    fn name(&self) -> String {
        let name = match self.kind {
            PassCutKind::Unrelated => "pass_unrelated_energy",
            PassCutKind::Flags => "pass_cut_flags",
        };

        name.to_string()
    }

    fn sync(&self) {
        block_sync(&self.client);
    }
}
