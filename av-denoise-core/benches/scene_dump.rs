//! Dumps the scene reading of a y4m clip
//!
//! It denoises the clip's luma plane with the default nl4d luma filter and writes each centre's
//! map, frame sigma and the pass fields into `--out`.
//!
//! ```text
//! cargo bench -p av-denoise-core --bench scene_dump -- --device discrete:0 --input clip.y4m --out scene/
//! ```

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use av_denoise_core::bench_api::Device;
use av_denoise_core::bench_api::scene::dump_scene;
use av_denoise_core::testing;
use clap::Parser;

/// An 8-bit y4m clip's luma planes as normalised samples.
struct LumaClip {
    width: u32,
    height: u32,
    frames: Vec<Vec<f32>>,
}

fn read_luma(path: &Path, limit: usize) -> LumaClip {
    let file = File::open(path).expect("the y4m opens");
    let reader = BufReader::new(file);
    let mut decoder = y4m::decode(reader).expect("the y4m header decodes");
    assert_eq!(decoder.get_bit_depth(), 8, "only 8-bit y4m is supported");

    let width = decoder.get_width() as u32;
    let height = decoder.get_height() as u32;
    let mut frames = Vec::new();

    while frames.len() < limit {
        let frame = match decoder.read_frame() {
            Ok(frame) => frame,
            Err(y4m::Error::EOF) => break,
            Err(other) => panic!("the y4m frame decodes: {other:?}"),
        };

        let luma = frame
            .get_y_plane()
            .iter()
            .map(|sample| f32::from(*sample) / 255.0)
            .collect();
        frames.push(luma);
    }

    LumaClip {
        width,
        height,
        frames,
    }
}

#[derive(clap::Parser, Debug)]
#[command(about = "Dumps the scene reading of a y4m clip", long_about = None)]
struct Cli {
    /// GPU device to bind to, one of `default`, `discrete[:N]`, `integrated[:N]`, `virtual[:N]` or `cpu`.
    #[arg(long, default_value = "default")]
    device: Device,

    /// The 8-bit y4m clip to read.
    #[arg(long)]
    input: PathBuf,

    /// The folder the readings are written into.
    #[arg(long)]
    out: PathBuf,

    /// The most frames read from the clip.
    #[arg(long, default_value_t = usize::MAX)]
    frames: usize,

    /// The temporal radius the pass fields serve.
    #[arg(long, default_value_t = 2)]
    radius: u32,

    /// Swallowed, since cargo passes this when invoking the bench binary.
    #[arg(long, hide = true)]
    bench: bool,
}

fn main() {
    let cli = Cli::parse();

    let accelerator = testing::test_accelerator();
    let device = testing::device_on(accelerator, cli.device);
    eprintln!("device: {device:?}");
    let client = device.client();

    let clip = read_luma(&cli.input, cli.frames);
    let dumped = dump_scene(
        &client,
        clip.width,
        clip.height,
        &clip.frames,
        cli.radius,
        &cli.out,
    );
    dumped.expect("the scene dump");

    println!("{} frames -> {}", clip.frames.len(), cli.out.display());
}
