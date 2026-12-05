//! Dumps the motion pass fields of a y4m clip, or prints the pass ring's memory
//!
//! With `--input` it runs the pass over the clip's luma plane as a front does and writes every
//! centre's fields into `--out`. Without it, it prints the ring bytes of a default nl4d front at
//! 1080p and 2160p.
//!
//! The clip's luma is held in host memory, and frames upload to the GPU one window at a time.
//!
//! ```text
//! cargo bench -p av-denoise-core --bench pass_dump -- --device discrete:0 --input clip.y4m --out fields/
//! ```

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use av_denoise_core::bench_api::Device;
use av_denoise_core::bench_api::motion_pass::{dump_fields, pass_ring_bytes};
use av_denoise_core::testing;
use clap::Parser;

/// The frame sizes the ring memory is printed for.
const MEMORY_SIZES: [(u32, u32); 2] = [(1920, 1080), (3840, 2160)];

/// An 8-bit y4m clip's luma planes as normalised samples.
struct LumaClip {
    width: u32,
    height: u32,
    frames: Vec<Vec<f32>>,
}

fn read_luma(path: &Path) -> LumaClip {
    let file = File::open(path).expect("the y4m opens");
    let reader = BufReader::new(file);
    let mut decoder = y4m::decode(reader).expect("the y4m header decodes");
    assert_eq!(decoder.get_bit_depth(), 8, "only 8-bit y4m is supported");

    let width = decoder.get_width() as u32;
    let height = decoder.get_height() as u32;
    let mut frames = Vec::new();

    loop {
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
#[command(about = "Dumps the motion pass fields of a y4m clip", long_about = None)]
struct Cli {
    /// GPU device to bind to, one of `default`, `discrete[:N]`, `integrated[:N]`, `virtual[:N]` or `cpu`.
    #[arg(long, default_value = "default")]
    device: Device,

    /// The 8-bit y4m clip to run the pass over.
    #[arg(long, requires = "out")]
    input: Option<PathBuf>,

    /// The folder the fields are written into.
    #[arg(long)]
    out: Option<PathBuf>,

    /// The temporal radius the pass serves.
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

    let (Some(input), Some(out)) = (cli.input, cli.out) else {
        for (width, height) in MEMORY_SIZES {
            let bytes = pass_ring_bytes(&client, width, height);
            println!("pass ring {width}x{height}: {bytes} bytes");
        }

        return;
    };

    let clip = read_luma(&input);
    let dumped = dump_fields(&client, clip.width, clip.height, &clip.frames, cli.radius, &out);
    dumped.expect("the pass fields dump");

    println!("{} centres -> {}", clip.frames.len(), out.display());
}
