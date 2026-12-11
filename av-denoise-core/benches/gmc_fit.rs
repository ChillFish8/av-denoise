//! Prints the camera model fitted to each adjacent frame pair of a y4m clip
//!
//! It runs the pair model producer with the default nl4d search over the clip's luma plane. Each
//! line holds the pair index, the valid flag and the model as a row-major 2x3 matrix mapping an
//! older-frame position to the newer frame.
//!
//! ```text
//! cargo bench -p av-denoise-core --bench gmc_fit -- --device discrete:1 --input clip.y4m
//! ```

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use av_denoise_core::SampleFormat;
use av_denoise_core::bench_api::Device;
use av_denoise_core::bench_api::gpu_io::GpuClient;
use av_denoise_core::bench_api::motion::MODEL_WORDS;
use av_denoise_core::bench_api::motion_gpu::BenchPairModelProducer;
use clap::Parser;

/// The model ring's depth, which only has to hold the pair just fitted.
const RING_DEPTH: u32 = 4;

struct LumaReader {
    decoder: y4m::Decoder<BufReader<File>>,
}

impl LumaReader {
    fn open(path: &Path) -> Self {
        let file = File::open(path).expect("the y4m opens");
        let reader = BufReader::new(file);
        let decoder = y4m::decode(reader).expect("the y4m header decodes");
        assert_eq!(decoder.get_bit_depth(), 8, "only 8-bit y4m is supported");

        Self { decoder }
    }

    fn dims(&self) -> (u32, u32) {
        let width = self.decoder.get_width() as u32;
        let height = self.decoder.get_height() as u32;

        (width, height)
    }

    fn next_luma(&mut self) -> Option<Vec<f32>> {
        let frame = match self.decoder.read_frame() {
            Ok(frame) => frame,
            Err(y4m::Error::EOF) => return None,
            Err(other) => panic!("the y4m frame decodes: {other:?}"),
        };

        let luma = frame
            .get_y_plane()
            .iter()
            .map(|sample| f32::from(*sample) / 255.0)
            .collect();
        Some(luma)
    }
}

fn model_line(words: &[f32]) -> String {
    let [a, b, tx, ty, valid] = words else {
        panic!("a model holds {MODEL_WORDS} words");
    };

    let flag = u32::from(*valid != 0.0);
    format!("{flag} {a:.8} {:.8} {tx:.8} {b:.8} {a:.8} {ty:.8}", -b)
}

#[derive(clap::Parser, Debug)]
#[command(about = "Prints the camera model fitted to each frame pair of a y4m clip", long_about = None)]
struct Cli {
    /// GPU device to bind to, one of `default`, `discrete[:N]`, `integrated[:N]`, `virtual[:N]` or `cpu`.
    #[arg(long, default_value = "default")]
    device: Device,

    /// The 8-bit y4m clip to fit.
    #[arg(long)]
    input: PathBuf,

    /// Swallowed, since cargo passes this when invoking the bench binary.
    #[arg(long, hide = true)]
    bench: bool,
}

fn main() {
    let cli = Cli::parse();

    let client = GpuClient::open(cli.device).expect("opening GPU device");
    eprintln!("device: {}", client.properties().name);

    let mut reader = LumaReader::open(&cli.input);
    let (width, height) = reader.dims();
    let mut producer = BenchPairModelProducer::new(&client, width, height, SampleFormat::F32, RING_DEPTH)
        .expect("producer construction");

    println!("{width} {height}");

    let mut frame = 0u32;
    while let Some(luma) = reader.next_luma() {
        let plane = client.upload(&luma).expect("luma upload");
        producer
            .push(&client, &plane, frame)
            .expect("the producer push succeeds");

        if frame > 0 {
            let ring_words: Vec<f32> = client.read(producer.models()).expect("the ring reads back");
            let slot = frame % RING_DEPTH;
            let start = (slot * MODEL_WORDS) as usize;
            let end = start + MODEL_WORDS as usize;
            let line = model_line(&ring_words[start..end]);
            println!("{} {line}", frame - 1);
        }

        frame += 1;
    }
}
