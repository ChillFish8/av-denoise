mod kernels;

use av_denoise_core::bench_api::Device;
use av_denoise_core::bench_api::motion_pass::{PassFineKind, PassStatsKind, pass_level_count};
use av_denoise_core::bench_api::noise_colour::ColourStage;
use av_denoise_core::bench_api::noise_reading::ReadingStage;
use av_denoise_core::bench_api::tune_sites::{
    AccumulateCandidate,
    CollabVariant,
    TruemotionCandidate,
    WindowCandidate,
};
use av_denoise_core::testing;
use av_denoise_core::tune::SiteCandidate;
use clap::Parser;
use cubecl::prelude::*;
use kernels::accumulate::AccumulateBench;
use kernels::bilateral::BilateralBench;
use kernels::cast_f16::CastF16Bench;
use kernels::cell_map::{CellMapReadingsBench, CellMapStep, CellMapStepBench};
use kernels::collab_aggregate::{CollabNormaliseBench, CollabZeroAccumBench};
use kernels::collab_fused::{CollabFusedBench, fitted_variants};
use kernels::collab_split::{CollabSplitBench, fitted_split_kernels};
use kernels::compilation_cache::install_bench_compilation_cache;
use kernels::copy::CopyBench;
use kernels::distance::DistanceBench;
use kernels::distance_pair::DistancePairBench;
use kernels::distance_pair_ref::DistancePairRefBench;
use kernels::distance_ref::DistanceRefBench;
use kernels::egress::{EgressBench, EgressFormat};
use kernels::finish::FinishBench;
use kernels::fused_window::{WindowBench, WindowKernel};
use kernels::grain::{
    GRAIN_SIZES,
    GrainMeasureBench,
    GrainPersistBench,
    GrainProjectBench,
    GrainReducePartialsBench,
    GrainSaveVectorsBench,
};
use kernels::horizontal_sum::HSumBench;
use kernels::horizontal_sum_pair::HSumPairBench;
use kernels::ingest::{IngestBench, IngestFormat};
use kernels::mc_block_match_coarse::BlockMatchCoarseBench;
use kernels::mc_block_match_fine::BlockMatchFineBench;
use kernels::mc_chain_compose::ChainComposeBench;
use kernels::mc_chroma_map::{ChromaMapBench, ConfidenceMapBench};
use kernels::mc_compose_models::ComposeModelsBench;
use kernels::mc_confidence::McConfidenceBench;
use kernels::mc_downscale::DownscaleBench;
use kernels::mc_escalate::{
    EscalateStageBench,
    FailingShare,
    FlagFailuresBench,
    GrainSearchBench,
    MeasureFloorBench,
    TrackedFineBench,
};
use kernels::mc_fit_model::{FitKernel, FitModelBench};
use kernels::mc_warp::WarpBench;
use kernels::mv_truemotion::MvTruemotionBench;
use kernels::noise_gpu::{
    ColourBench,
    FoldBench,
    FoldStage,
    ReadingBench,
    SelectBench,
    SelectShape,
    SelectStage,
};
use kernels::noise_partial::NoisePartialBench;
use kernels::noise_spectrum::NoiseSpectrumBench;
use kernels::pass_gather::{PassGatherBench, PassPlaneBench};
use kernels::pass_search::{PassFineBench, PassGuideBench, PassSearchBench, PassStatsBench};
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

    let ingest_cases = [
        (1920, 1080, 1, "luma", IngestFormat::U8),
        (960, 540, 2, "chroma", IngestFormat::U16Ten),
        (1920, 1080, 1, "luma", IngestFormat::F32),
    ];
    for (width, height, channels, channel_name, format) in ingest_cases {
        run(IngestBench {
            client: client.clone(),
            width,
            height,
            channels,
            channel_name,
            format,
        });
    }

    let egress_cases = [
        (1920, 1080, 1, "luma", EgressFormat::U8),
        (960, 540, 2, "chroma", EgressFormat::U16Ten),
        (1920, 1080, 1, "luma", EgressFormat::F32),
    ];
    for (width, height, channels, channel_name, format) in egress_cases {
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

    // `luma_fields` off as nlmeans and nl4d's chroma plane run it, and on as nl4d runs it with the
    // noise map. The compensated rows follow a uniform pan, as a pass reading along its motion
    // field does.
    run(TemporalNoiseStatsBench {
        client: client.clone(),
        luma_fields: false,
        compensated: false,
    });
    run(TemporalNoiseStatsBench {
        client: client.clone(),
        luma_fields: false,
        compensated: true,
    });
    run(TemporalNoiseStatsBench {
        client: client.clone(),
        luma_fields: true,
        compensated: false,
    });
    run(TemporalNoiseStatsBench {
        client: client.clone(),
        luma_fields: true,
        compensated: true,
    });
    run(TemporalStatsCutGateBench {
        client: client.clone(),
    });

    run(NoiseSpectrumBench {
        client: client.clone(),
    });

    for texture_guard in [false, true] {
        run(CellMapReadingsBench {
            client: client.clone(),
            texture_guard,
        });
    }

    for step in [CellMapStep::Pool, CellMapStep::Finish] {
        run(CellMapStepBench {
            client: client.clone(),
            step,
        });
    }

    // The radix select on the luma sample batch, and its last pass on the curve batch.
    let select_rows = [
        (SelectStage::Pass(0), SelectShape::LumaSample),
        (SelectStage::Pass(1), SelectShape::LumaSample),
        (SelectStage::Resolve, SelectShape::LumaSample),
        (SelectStage::Pass(2), SelectShape::Curve),
    ];
    for (stage, shape) in select_rows {
        run(SelectBench {
            client: client.clone(),
            stage,
            shape,
        });
    }

    // Each launch of a slot's reading, on the luma plane with the quarter fields and on chroma.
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
                curve: false,
            });
        }
    }

    // The luma curve's launches on a smooth gradient whose quarters fill every bin.
    let curve_stages = [
        ReadingStage::CurveBins,
        ReadingStage::CurveBatch,
        ReadingStage::SampleFinish,
    ];
    for stage in curve_stages {
        run(ReadingBench {
            client: client.clone(),
            stage,
            chroma: false,
            curve: true,
        });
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
            run(BlockMatchFineBench {
                client: client.clone(),
                neighbours,
                model_candidate,
            });
        }
        run(McConfidenceBench {
            client: client.clone(),
            neighbours,
        });
    }

    // Escalation runs at one neighbour and at four, with none, a tenth or all of the blocks failing.
    for &neighbours in BENCH_NEIGHBOURS {
        for search_radius in [2, 4] {
            run(TrackedFineBench {
                client: client.clone(),
                neighbours,
                search_radius,
            });
        }
        run(MeasureFloorBench {
            client: client.clone(),
            neighbours,
        });
        run(FlagFailuresBench {
            client: client.clone(),
            neighbours,
        });
        for &share in FailingShare::ALL {
            run(EscalateStageBench {
                client: client.clone(),
                neighbours,
                stage_radius: 4,
                share,
            });
        }
        for adaptive in [false, true] {
            run(GrainSearchBench {
                client: client.clone(),
                neighbours,
                adaptive,
            });
        }
    }

    run(ChainComposeBench {
        client: client.clone(),
    });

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

    // Each truemotion launch covers every neighbour, so every candidate runs at one neighbour and at four.
    for &neighbours in BENCH_NEIGHBOURS {
        for &candidate in TruemotionCandidate::ALL {
            run(MvTruemotionBench {
                client: client.clone(),
                candidate,
                neighbours,
                static_field: false,
            });
        }
    }

    // Zero fields, where every candidate but the camera model's repeats.
    for &candidate in TruemotionCandidate::ALL {
        run(MvTruemotionBench {
            client: client.clone(),
            candidate,
            neighbours: 4,
            static_field: true,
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
                noise_curve: false,
                colour: false,
                pooled: false,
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
            });
        }
    }

    let collab_baseline = CollabVariant::for_client(&client);

    run(CollabFusedBench {
        client: client.clone(),
        channels: 1,
        channel_name: "luma",
        split_mv: false,
        noise_curve: true,
        colour: false,
        pooled: false,
        candidate: collab_baseline,
    });
    run(CollabFusedBench {
        client: client.clone(),
        channels: 1,
        channel_name: "luma",
        split_mv: false,
        noise_curve: true,
        colour: false,
        pooled: true,
        candidate: collab_baseline,
    });

    for &(channels, channel_name) in CHANNELS {
        let luma = channels == 1;
        run(CollabFusedBench {
            client: client.clone(),
            channels,
            channel_name,
            split_mv: false,
            noise_curve: luma,
            colour: true,
            pooled: false,
            candidate: collab_baseline,
        });
    }

    for &(channels, channel_name) in CHANNELS {
        run(CollabFusedBench {
            client: client.clone(),
            channels,
            channel_name,
            split_mv: true,
            noise_curve: false,
            colour: false,
            pooled: false,
            candidate: collab_baseline,
        });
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

    for level_index in 0..pass_level_count() {
        run(PassGuideBench {
            client: client.clone(),
            level_index,
        });
        run(PassSearchBench {
            client: client.clone(),
            level_index,
        });
    }

    for kind in [PassStatsKind::Quick, PassStatsKind::Level3] {
        run(PassStatsBench {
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
