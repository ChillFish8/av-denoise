//! Scores nl4d's motion field against synthetic clips with known motion
//!
//! Prints one table per arm. With no `--still` it runs on a synthetic texture and says so.
//!
//! ```text
//! cargo bench -p av-denoise-core --bench mc_accuracy -- \
//!     --device discrete:1 --still brick=/path/to/brick.pgm --still asterisk=/path/to/asterisk.pgm
//! ```

use std::path::PathBuf;

use av_denoise_core::bench_api::flow_run::BenchFlowRun;
use av_denoise_core::bench_api::harness::{Clip, KindScore, MotionClass, Score, Still, score, synthesise};
use av_denoise_core::bench_api::io::GpuClient;
use av_denoise_core::bench_api::{Device, HostIo, Nl4dDenoiser, Nl4dParams};
use clap::Parser;

/// Grain levels on the 8-bit scale.
const GRAIN: [f32; 4] = [2.0, 6.0, 12.0, 20.0];

struct NamedStill {
    name: String,
    still: Still,
}

enum ArmKind {
    Denoiser(fn() -> Nl4dParams),
    FlowPass,
}

struct Arm {
    name: &'static str,
    kind: ArmKind,
}

fn arms() -> Vec<Arm> {
    vec![
        Arm {
            name: "baseline",
            kind: ArmKind::Denoiser(Nl4dParams::default),
        },
        Arm {
            name: "flow_pass",
            kind: ArmKind::FlowPass,
        },
    ]
}

fn parse_still(spec: &str) -> Result<NamedStill, String> {
    let (name, path) = spec
        .split_once('=')
        .ok_or_else(|| format!("--still expects name=path, got {spec}"))?;
    let path_buf = PathBuf::from(path);
    let bytes = std::fs::read(path_buf).map_err(|err| format!("{path}: {err}"))?;
    let still = Still::from_pgm(&bytes)?;

    Ok(NamedStill {
        name: name.to_string(),
        still,
    })
}

fn run_clip(client: &GpuClient, mut params: Nl4dParams, clip: &Clip, sigma: f32) -> Score {
    // Pin sigma so synthetic clips do not stall in the scene noise look-ahead, letting the
    // `2 * temporal_radius + 1` frame clip run a full motion pass centred on `temporal_radius`.
    params.hq.sigma_override.get_or_insert(sigma);

    let mut denoiser =
        Nl4dDenoiser::new(client, params, clip.width, clip.height).expect("construction failed");
    for frame in &clip.frames {
        denoiser.push_frame(frame);
        let _ = denoiser.denoise().expect("denoise failed");
    }

    let snapshot = denoiser
        .motion_snapshot()
        .expect("snapshot readback failed")
        .expect("a pass ran once the window filled");

    score(clip, &snapshot, 0)
}

fn print_kind(label: &str, kind: &KindScore) {
    if kind.patches == 0 {
        return;
    }

    let corner_rate = 100.0 * kind.in_window_rate_corner();
    let covering_rate = 100.0 * kind.in_window_rate_covering();
    let epe_mean = kind.epe_mean();
    let epe_p95 = kind.epe_p95();
    let confidence = kind.confidence_median();

    println!(
        "    {label:<9} {:>6}  corner {:>5.1}%  covering {:>5.1}%  epe {:>5.2} / p95 {:>5.2}  conf {:>4.2}",
        kind.patches, corner_rate, covering_rate, epe_mean, epe_p95, confidence,
    );
}

fn run_all(client: &GpuClient, stills: &[NamedStill]) {
    for arm in arms() {
        println!();
        println!("=== arm: {} ===", arm.name);

        for still in stills {
            for class in MotionClass::ALL {
                for grain in GRAIN {
                    let sigma = grain / 255.0;
                    let clip_score = match arm.kind {
                        ArmKind::Denoiser(make_params) => {
                            let params = make_params();
                            let clip = synthesise(&still.still, class, params.temporal_radius, sigma, 7);
                            run_clip(client, params, &clip, sigma)
                        },
                        ArmKind::FlowPass => {
                            let radius = Nl4dParams::default().temporal_radius;
                            let clip = synthesise(&still.still, class, radius, sigma, 7);
                            let snapshot = BenchFlowRun::snapshot_clip(
                                client,
                                clip.width,
                                clip.height,
                                clip.radius,
                                &clip.frames,
                                true,
                            )
                            .expect("flow_pass snapshot failed");
                            score(&clip, &snapshot, 0)
                        },
                    };
                    let class_label = class.label();

                    println!("  {:<10} {:<9} grain {grain:>4.0}", still.name, class_label);
                    if clip_score.cut_hits > 0 || clip_score.cut_misses > 0 || clip_score.false_cuts > 0 {
                        println!(
                            "    cuts      hits {}  misses {}  false {}",
                            clip_score.cut_hits, clip_score.cut_misses, clip_score.false_cuts,
                        );
                    }
                    print_kind("plain", &clip_score.plain);
                    print_kind("boundary", &clip_score.boundary);
                    print_kind("occluded", &clip_score.occluded);
                }
            }
        }
    }
}

#[derive(clap::Parser, Debug)]
#[command(about = "Motion-field accuracy against synthetic known-motion clips", long_about = None)]
struct Cli {
    /// GPU device to bind to, one of `default`, `discrete[:N]`, `integrated[:N]`, `virtual[:N]` or `cpu`.
    #[arg(long, default_value = "default")]
    device: Device,

    /// A still to build clips from, as `name=path.pgm`. Repeatable.
    #[arg(long = "still")]
    stills: Vec<String>,

    /// Swallowed, since cargo passes this when invoking the bench binary.
    #[arg(long, hide = true)]
    bench: bool,
}

fn main() {
    let cli = Cli::parse();

    let stills: Vec<NamedStill> = if cli.stills.is_empty() {
        println!("no --still given, running on a synthetic 256x256 texture");
        let still = Still::synthetic(256, 256);
        let synthetic = NamedStill {
            name: "synthetic".to_string(),
            still,
        };

        vec![synthetic]
    } else {
        cli.stills
            .iter()
            .map(|spec| parse_still(spec).unwrap_or_else(|err| panic!("{err}")))
            .collect()
    };

    let client = GpuClient::open(cli.device).expect("opening GPU device");
    println!("device: {}", client.properties().name);
    run_all(&client, &stills);
}
