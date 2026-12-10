mod kernels;

use av_denoise_core::bench_api::Device;
use av_denoise_core::bench_api::collab::supports_f16_search;
use av_denoise_core::bench_api::motion_pass::{
    PassCutKind,
    PassFineKind,
    PassSearchLevel,
    PassStatsKind,
    pass_level_count,
};
use av_denoise_core::bench_api::noise_colour::ColourStage;
use av_denoise_core::bench_api::noise_reading::ReadingStage;
use av_denoise_core::bench_api::tune_sites::{
    AccumulateCandidate,
    CollabVariant,
    SearchVariant,
    WindowCandidate,
};
use av_denoise_core::testing;
use av_denoise_core::tune::SiteCandidate;
use clap::Parser;
use cubecl::prelude::*;
use kernels::accumulate::AccumulateBench;
use kernels::bilateral::BilateralBench;
use kernels::cast_f16::CastF16Bench;
use kernels::collab_aggregate::{CollabNormaliseBench, CollabZeroAccumBench};
use kernels::collab_fused::{CollabFusedBench, fitted_variants};
use kernels::collab_split::{CollabSplitBench, SplitKernel, fitted_split_kernels};
use kernels::compilation_cache::install_bench_compilation_cache;
use kernels::copy::CopyBench;
use kernels::distance::DistanceBench;
use kernels::distance_pair::DistancePairBench;
use kernels::distance_pair_ref::DistancePairRefBench;
use kernels::distance_ref::DistanceRefBench;
use kernels::egress::{EGRESS_CASES, EgressBench};
use kernels::finish::FinishBench;
use kernels::fused_window::{WindowBench, WindowKernel};
use kernels::grain::{
    GRAIN_SIZES,
    GrainMeasureBench,
    GrainPersistBench,
    GrainPersistReduceBench,
    GrainProjectBench,
    GrainReducePartialsBench,
    GrainSaveVectorsBench,
};
use kernels::grain_autocov::GrainAutocovBench;
use kernels::horizontal_sum::HSumBench;
use kernels::horizontal_sum_pair::HSumPairBench;
use kernels::ingest::{INGEST_CASES, IngestBench};
use kernels::mc_block_match_coarse::BlockMatchCoarseBench;
use kernels::mc_block_match_fine::BlockMatchFineBench;
use kernels::mc_chroma_map::{ChromaMapBench, ConfidenceMapBench};
use kernels::mc_compose_models::ComposeModelsBench;
use kernels::mc_downscale::DownscaleBench;
use kernels::mc_fit_model::{FitKernel, FitModelBench};
use kernels::mc_warp::WarpBench;
use kernels::noise_gpu::{ColourBench, FoldBench, FoldStage, ReadingBench, SelectBench, SelectStage};
use kernels::noise_partial::NoisePartialBench;
use kernels::noise_spectrum::NoiseSpectrumBench;
use kernels::pass_gather::{PassGatherBench, PassPlaneBench};
use kernels::pass_search::{
    PassCutBench,
    PassDownsampleBench,
    PassFineBench,
    PassGuideBench,
    PassSearchBench,
    PassStatsBench,
};
use kernels::scene_cells::SceneCellsBench;
use kernels::scene_map::{SceneColourBench, ScenePredictBench};
use kernels::temporal_noise_stats::TemporalNoiseStatsBench;
use kernels::temporal_stats_cut_gate::TemporalStatsCutGateBench;
use kernels::vertical_weight::VWeightBench;
use kernels::vweight_pair_accumulate::VWeightPairAccBench;
use kernels::zero::ZeroBench;
use kernels::{BENCH_NEIGHBOURS, CHANNELS, print_header, run};

fn run_all(backend: &str, client: Client) {
    println!();
    println!("--- {backend} ---");
    print_header();

    for &(channels, channel_name) in CHANNELS {
        run(CopyBench {
            client: client.clone(),
            channels,
            channel_name,
        });
    }

    let cast_cases = [(1920, 1080, 1, "luma"), (960, 540, 2, "chroma")];
    for (width, height, channels, channel_name) in cast_cases {
        run(CastF16Bench {
            client: client.clone(),
            width,
            height,
            channels,
            channel_name,
        });
    }

    for (width, height, channels, channel_name, format) in INGEST_CASES {
        run(IngestBench {
            client: client.clone(),
            width,
            height,
            channels,
            channel_name,
            format,
        });
    }

    for (width, height, channels, channel_name, format) in EGRESS_CASES {
        run(EgressBench {
            client: client.clone(),
            width,
            height,
            channels,
            channel_name,
            format,
        });
    }

    for &(channels, channel_name) in CHANNELS {
        run(ZeroBench {
            client: client.clone(),
            channels,
            channel_name,
        });
    }

    for kernel in WindowKernel::ALL {
        for &candidate in WindowCandidate::ALL {
            for &(channels, channel_name) in CHANNELS {
                run(WindowBench {
                    client: client.clone(),
                    channels,
                    channel_name,
                    kernel,
                    candidate,
                });
            }
        }
    }

    for &(channels, channel_name) in CHANNELS {
        run(DistanceBench {
            client: client.clone(),
            channels,
            channel_name,
        });
    }

    for &(channels, channel_name) in CHANNELS {
        run(DistanceRefBench {
            client: client.clone(),
            channels,
            channel_name,
        });
    }

    for &(channels, channel_name) in CHANNELS {
        run(DistancePairBench {
            client: client.clone(),
            channels,
            channel_name,
        });
    }

    for &(channels, channel_name) in CHANNELS {
        run(DistancePairRefBench {
            client: client.clone(),
            channels,
            channel_name,
        });
    }

    run(HSumBench {
        client: client.clone(),
    });
    run(HSumPairBench {
        client: client.clone(),
    });
    run(VWeightBench {
        client: client.clone(),
    });

    for &(channels, channel_name) in CHANNELS {
        run(VWeightPairAccBench {
            client: client.clone(),
            channels,
            channel_name,
        });
    }

    for &candidate in AccumulateCandidate::ALL {
        for &(channels, channel_name) in CHANNELS {
            run(AccumulateBench {
                client: client.clone(),
                channels,
                channel_name,
                candidate,
            });
        }
    }

    for &(channels, channel_name) in CHANNELS {
        run(FinishBench {
            client: client.clone(),
            channels,
            channel_name,
        });
    }

    for &(channels, channel_name) in CHANNELS {
        run(BilateralBench {
            client: client.clone(),
            channels,
            channel_name,
        });
    }

    run(NoisePartialBench {
        client: client.clone(),
    });

    // The rows follow a uniform pan, as a pass reading along its motion field does.
    for chroma in [false, true] {
        run(TemporalNoiseStatsBench {
            client: client.clone(),
            chroma,
        });
    }

    run(TemporalStatsCutGateBench {
        client: client.clone(),
    });

    run(NoiseSpectrumBench {
        client: client.clone(),
    });

    run(GrainAutocovBench {
        client: client.clone(),
    });

    // The radix select on the luma sample batch.
    let select_stages = [SelectStage::Pass(0), SelectStage::Pass(1), SelectStage::Resolve];
    for stage in select_stages {
        run(SelectBench {
            client: client.clone(),
            stage,
        });
    }

    // Each launch of a slot's reading, on the luma and chroma planes.
    let reading_stages = [
        ReadingStage::BlockDerive,
        ReadingStage::BlockAccept,
        ReadingStage::SampleFinish,
    ];
    for stage in reading_stages {
        for chroma in [false, true] {
            run(ReadingBench {
                client: client.clone(),
                stage,
                chroma,
            });
        }
    }

    // The stream state's launches, a window fold alone and with the offset tables, and the history
    // record.
    let fold_stages = [FoldStage::Window, FoldStage::WindowWithTables, FoldStage::Record];
    for stage in fold_stages {
        run(FoldBench {
            client: client.clone(),
            stage,
        });
    }

    // The colour cells' block means over every plane, then each pass's pooling, window sum, cell
    // levels and grain model fit.
    run(ColourBench {
        client: client.clone(),
        stage: ColourStage::Means,
        chroma: false,
    });
    let pass_stages = [
        ColourStage::Pool,
        ColourStage::Window,
        ColourStage::Levels,
        ColourStage::Fit,
    ];
    for stage in pass_stages {
        for chroma in [false, true] {
            run(ColourBench {
                client: client.clone(),
                stage,
                chroma,
            });
        }
    }

    // Pyramid build and block matching are luma-only since motion estimation ignores chroma. Warp
    // runs per channel mode because its memory traffic scales with the channel count.
    run(DownscaleBench {
        client: client.clone(),
    });

    // Each block-match launch covers every neighbour, so they run at one neighbour and at four.
    for &neighbours in BENCH_NEIGHBOURS {
        for model_candidate in [false, true] {
            run(BlockMatchCoarseBench {
                client: client.clone(),
                neighbours,
                model_candidate,
            });
            for write_sad in [false, true] {
                run(BlockMatchFineBench {
                    client: client.clone(),
                    neighbours,
                    model_candidate,
                    write_sad,
                });
            }
        }
    }

    run(ChromaMapBench {
        client: client.clone(),
    });

    run(ConfidenceMapBench {
        client: client.clone(),
    });

    run(ComposeModelsBench {
        client: client.clone(),
    });

    for &kernel in FitKernel::ALL {
        run(FitModelBench {
            client: client.clone(),
            kernel,
        });
    }

    for &size in GRAIN_SIZES {
        run(GrainSaveVectorsBench {
            client: client.clone(),
            size,
        });
        run(GrainMeasureBench {
            client: client.clone(),
            size,
            chroma: false,
        });
        run(GrainMeasureBench {
            client: client.clone(),
            size,
            chroma: true,
        });
        run(GrainReducePartialsBench {
            client: client.clone(),
            size,
        });
        run(GrainProjectBench {
            client: client.clone(),
            size,
            chroma: false,
        });
        run(GrainProjectBench {
            client: client.clone(),
            size,
            chroma: true,
        });
        run(GrainPersistBench {
            client: client.clone(),
            size,
        });
        run(GrainPersistReduceBench {
            client: client.clone(),
            size,
        });
    }

    // A clipped walk deadlocks on CUDA, so only the variants the device fits are launched.
    for &(channels, channel_name) in CHANNELS {
        let variants = fitted_variants(&client, channels, channel_name);

        for candidate in variants {
            run(CollabFusedBench {
                client: client.clone(),
                channels,
                channel_name,
                split_mv: false,
                colour: false,
                pooled: false,
                f16_search: false,
                candidate,
            });
        }
    }

    for &(channels, channel_name) in CHANNELS {
        let kernels = fitted_split_kernels(&client, channels, channel_name);

        for kernel in kernels {
            run(CollabSplitBench {
                client: client.clone(),
                channels,
                channel_name,
                kernel,
                f16_search: false,
            });
        }
    }

    let collab_baseline = CollabVariant::for_client(&client);

    // The f16 search rows only run where the device can store and compute f16.
    let f16_supported = supports_f16_search(&client);
    let mut search_types = vec![false];
    if f16_supported {
        search_types.push(true);
    }

    for &f16_search in &search_types {
        run(CollabFusedBench {
            client: client.clone(),
            channels: 1,
            channel_name: "luma",
            split_mv: false,
            colour: false,
            pooled: true,
            f16_search,
            candidate: collab_baseline,
        });
        run(CollabFusedBench {
            client: client.clone(),
            channels: 2,
            channel_name: "chroma",
            split_mv: false,
            colour: true,
            pooled: false,
            f16_search,
            candidate: collab_baseline,
        });

        for &(channels, channel_name) in CHANNELS {
            run(CollabFusedBench {
                client: client.clone(),
                channels,
                channel_name,
                split_mv: true,
                colour: false,
                pooled: false,
                f16_search,
                candidate: collab_baseline,
            });
        }
    }

    if f16_supported {
        let search_baseline = SearchVariant(collab_baseline);

        for &(channels, channel_name) in CHANNELS {
            run(CollabSplitBench {
                client: client.clone(),
                channels,
                channel_name,
                kernel: SplitKernel::Search(search_baseline),
                f16_search: true,
            });
        }
    }

    for &(channels, channel_name) in CHANNELS {
        run(CollabNormaliseBench {
            client: client.clone(),
            channels,
            channel_name,
        });
    }

    for &(channels, channel_name) in CHANNELS {
        run(CollabZeroAccumBench {
            client: client.clone(),
            channels,
            channel_name,
        });
    }

    for &(channels, channel_name) in CHANNELS {
        run(WarpBench {
            client: client.clone(),
            channels,
            channel_name,
        });
    }

    run(PassDownsampleBench {
        client: client.clone(),
    });
    run(PassSearchBench {
        client: client.clone(),
        level: PassSearchLevel::Coarse,
    });

    for level_index in 0..pass_level_count() {
        run(PassGuideBench {
            client: client.clone(),
            level_index,
        });
        run(PassSearchBench {
            client: client.clone(),
            level: PassSearchLevel::Level(level_index),
        });
    }

    for kind in [PassStatsKind::Quick, PassStatsKind::Level3] {
        run(PassStatsBench {
            client: client.clone(),
            kind,
        });
    }

    for kind in [PassCutKind::Unrelated, PassCutKind::Flags] {
        run(PassCutBench {
            client: client.clone(),
            kind,
        });
    }

    for kind in [PassFineKind::Recalculate, PassFineKind::Subpixel] {
        run(PassFineBench {
            client: client.clone(),
            kind,
        });
    }

    for &(channels, channel_name) in CHANNELS {
        run(PassPlaneBench {
            client: client.clone(),
            channels,
            channel_name,
        });
    }

    run(PassGatherBench {
        client: client.clone(),
    });

    run(SceneCellsBench {
        client: client.clone(),
    });
    run(SceneColourBench {
        client: client.clone(),
    });
    run(ScenePredictBench {
        client: client.clone(),
    });

    println!();
}

#[derive(clap::Parser, Debug)]
#[command(about = "NLMeans per-kernel benchmarks", long_about = None)]
struct Cli {
    /// GPU device to bind to, one of `default`, `discrete[:N]`, `integrated[:N]`, `virtual[:N]` or `cpu`.
    #[arg(long, default_value = "default")]
    device: Device,

    /// Swallowed, since cargo passes this when invoking the bench binary.
    #[arg(long, hide = true)]
    bench: bool,

    /// Runs only the benches whose name contains this text, for example `nlm_window/32x16`.
    #[arg(long)]
    filter: Option<String>,
}

fn main() {
    let cli = Cli::parse();

    println!("NLMeans Per-Kernel Benchmarks - 1920x1080 (TimingMethod::Device)");
    println!("  override sample count with BENCH_NUM_SAMPLES=N (default 15)");

    if let Some(filter) = cli.filter.clone() {
        let _ = kernels::FILTER.set(filter);
    }

    install_bench_compilation_cache();

    let accelerator = testing::test_accelerator();
    let device = testing::device_on(accelerator, cli.device);
    println!("  device:   {device:?}");

    let client = device.client();
    run_all(accelerator, client);
}
