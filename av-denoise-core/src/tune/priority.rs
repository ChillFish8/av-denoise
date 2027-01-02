use av_gpu_client::tune::{
    BASELINE_FAMILY,
    Basis,
    DeviceClass,
    FamilyId,
    PipelineProfile,
    PriorityTable,
    SitePriority,
};

use super::sites::{
    COLLAB_FILTER,
    COLLAB_FUSED,
    COLLAB_SEARCH,
    FLOW_GUIDE_PREFILTER,
    FLOW_IC_SUBPIXEL,
    FLOW_L0_REFINE,
    FLOW_PM_L1,
    FLOW_PM_REFINE,
    NLM_ACCUMULATE,
    NLM_WINDOW,
};

/// AMD on Vulkan, from R9700 timings.
const AMD_VULKAN: PriorityTable = PriorityTable {
    sites: &[
        // groups4 -3..+6%, centre_tiled -7..+22%, groups16 +1..+6%, batched_on -1..+10%,
        // centre_sliding +9..+18%, walk_uniform +12..+24%
        SitePriority {
            site: COLLAB_FUSED,
            basis: Basis::Measured,
            order: &[
                BASELINE_FAMILY,
                FamilyId("groups4"),
                FamilyId("centre_tiled"),
                FamilyId("groups16"),
                FamilyId("batched_on"),
                FamilyId("centre_sliding"),
                FamilyId("walk_uniform"),
            ],
            skip: &[],
        },
        // centre_tiled -6..+17%, centre_sliding +8..+19%, walk_uniform +13..+17%,
        // batched_on +23%
        SitePriority {
            site: COLLAB_SEARCH,
            basis: Basis::Measured,
            order: &[
                BASELINE_FAMILY,
                FamilyId("centre_tiled"),
                FamilyId("centre_sliding"),
                FamilyId("walk_uniform"),
                FamilyId("batched_on"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: COLLAB_FILTER,
            basis: Basis::Expected,
            order: &[FamilyId("shuffle"), FamilyId("lds")],
            skip: &[],
        },
        // separable -52..-44%, direct 0%
        SitePriority {
            site: NLM_WINDOW,
            basis: Basis::Measured,
            order: &[FamilyId("separable"), FamilyId("direct")],
            skip: &[],
        },
        // No timings, default order
        SitePriority {
            site: NLM_ACCUMULATE,
            basis: Basis::Expected,
            order: &[FamilyId("thin32x16"), FamilyId("thin32x8")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_GUIDE_PREFILTER,
            basis: Basis::Expected,
            order: &[
                FamilyId("subhist"),
                FamilyId("subl1"),
                FamilyId("wg16x8"),
                FamilyId("wg16x16"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_IC_SUBPIXEL,
            basis: Basis::Expected,
            order: &[FamilyId("sub32"), FamilyId("wg64_tiled"), FamilyId("sub16")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_L0_REFINE,
            basis: Basis::Expected,
            order: &[
                FamilyId("sub32"),
                FamilyId("sub64"),
                FamilyId("wg8x8_tiled"),
                FamilyId("wg16x16"),
                FamilyId("sub16"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_PM_L1,
            basis: Basis::Expected,
            order: &[FamilyId("wg32x8"), FamilyId("wg16x16"), FamilyId("wg8x8")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_PM_REFINE,
            basis: Basis::Expected,
            order: &[FamilyId("wg32x8"), FamilyId("wg16x16"), FamilyId("wg8x8")],
            skip: &[],
        },
    ],
    // split -7%, baseline 0%, f32 +3%
    profiles_basis: Basis::Measured,
    profiles: &[
        PipelineProfile::SplitSearch,
        PipelineProfile::Baseline,
        PipelineProfile::F32Search,
    ],
};

/// NVIDIA from Volta onwards on Vulkan, from RTX 3050 Ti timings.
const NVIDIA: PriorityTable = PriorityTable {
    sites: &[
        // Representatives against the fastest candidate on luma: batched_on +6%,
        // centre_sliding +10%, groups16 +15%, centre_tiled +15%,
        // walk_uniform +19%, groups4 +38%
        SitePriority {
            site: COLLAB_FUSED,
            basis: Basis::Measured,
            order: &[
                BASELINE_FAMILY,
                FamilyId("batched_on"),
                FamilyId("centre_sliding"),
                FamilyId("groups16"),
                FamilyId("centre_tiled"),
                FamilyId("walk_uniform"),
                FamilyId("groups4"),
            ],
            skip: &[],
        },
        // Representatives against the fastest candidate on luma: centre_sliding 0%,
        // batched_on +7%, centre_tiled +10%, walk_uniform +29%
        SitePriority {
            site: COLLAB_SEARCH,
            basis: Basis::Measured,
            order: &[
                BASELINE_FAMILY,
                FamilyId("centre_slidingboxwide"),
                FamilyId("centre_slidingbox"),
                FamilyId("centre_sliding"),
                FamilyId("batched_on"),
                FamilyId("centre_tiled"),
                FamilyId("walk_uniform"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: COLLAB_FILTER,
            basis: Basis::Expected,
            order: &[FamilyId("shuffle"), FamilyId("lds")],
            skip: &[],
        },
        NVIDIA_WINDOW,
        NVIDIA_ACCUMULATE,
        // No timings, expected order
        SitePriority {
            site: FLOW_GUIDE_PREFILTER,
            basis: Basis::Expected,
            order: &[
                FamilyId("subhist"),
                FamilyId("subl1"),
                FamilyId("wg16x8"),
                FamilyId("wg16x16"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_IC_SUBPIXEL,
            basis: Basis::Expected,
            order: &[FamilyId("sub32"), FamilyId("wg64_tiled"), FamilyId("sub16")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_L0_REFINE,
            basis: Basis::Expected,
            order: &[
                FamilyId("sub32"),
                FamilyId("sub64"),
                FamilyId("wg8x8_tiled"),
                FamilyId("wg16x16"),
                FamilyId("sub16"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_PM_L1,
            basis: Basis::Expected,
            order: &[FamilyId("wg32x8"), FamilyId("wg16x16"), FamilyId("wg8x8")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_PM_REFINE,
            basis: Basis::Expected,
            order: &[FamilyId("wg32x8"), FamilyId("wg16x16"), FamilyId("wg8x8")],
            skip: &[],
        },
    ],
    // split_search fastest, then f32_search
    profiles_basis: Basis::Measured,
    profiles: &[
        PipelineProfile::SplitSearch,
        PipelineProfile::Baseline,
        PipelineProfile::F32Search,
    ],
};

// separable -42..-39%, direct 0%
const NVIDIA_WINDOW: SitePriority = SitePriority {
    site: NLM_WINDOW,
    basis: Basis::Measured,
    order: &[FamilyId("separable"), FamilyId("direct")],
    skip: &[],
};

// No timings, default order
const NVIDIA_ACCUMULATE: SitePriority = SitePriority {
    site: NLM_ACCUMULATE,
    basis: Basis::Expected,
    order: &[FamilyId("thin32x16"), FamilyId("thin32x8")],
    skip: &[],
};

/// NVIDIA before Volta.
const NVIDIA_PRE_VOLTA: PriorityTable = PriorityTable {
    sites: &[
        // No timings, expected order
        SitePriority {
            site: COLLAB_FUSED,
            basis: Basis::Expected,
            order: &[
                BASELINE_FAMILY,
                FamilyId("centre_tiled"),
                FamilyId("batched_on"),
                FamilyId("groups16"),
                FamilyId("groups4"),
                FamilyId("centre_sliding"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: COLLAB_SEARCH,
            basis: Basis::Expected,
            order: &[
                BASELINE_FAMILY,
                FamilyId("centre_tiled"),
                FamilyId("batched_on"),
                FamilyId("centre_sliding"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: COLLAB_FILTER,
            basis: Basis::Expected,
            order: &[FamilyId("shuffle"), FamilyId("lds")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: NLM_WINDOW,
            basis: Basis::Expected,
            order: &[FamilyId("separable"), FamilyId("direct")],
            skip: &[],
        },
        // No timings, default order
        SitePriority {
            site: NLM_ACCUMULATE,
            basis: Basis::Expected,
            order: &[FamilyId("thin32x16"), FamilyId("thin32x8")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_GUIDE_PREFILTER,
            basis: Basis::Expected,
            order: &[
                FamilyId("subhist"),
                FamilyId("subl1"),
                FamilyId("wg16x8"),
                FamilyId("wg16x16"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_IC_SUBPIXEL,
            basis: Basis::Expected,
            order: &[FamilyId("sub32"), FamilyId("wg64_tiled"), FamilyId("sub16")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_L0_REFINE,
            basis: Basis::Expected,
            order: &[
                FamilyId("sub32"),
                FamilyId("sub64"),
                FamilyId("wg8x8_tiled"),
                FamilyId("wg16x16"),
                FamilyId("sub16"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_PM_L1,
            basis: Basis::Expected,
            order: &[FamilyId("wg32x8"), FamilyId("wg16x16"), FamilyId("wg8x8")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_PM_REFINE,
            basis: Basis::Expected,
            order: &[FamilyId("wg32x8"), FamilyId("wg16x16"), FamilyId("wg8x8")],
            skip: &[],
        },
    ],
    // No timings, expected order
    profiles_basis: Basis::Expected,
    profiles: &[
        PipelineProfile::SplitSearch,
        PipelineProfile::Baseline,
        PipelineProfile::F32Search,
    ],
};

/// Apple GPUs, from Apple M6 timings on Metal.
const APPLE: PriorityTable = PriorityTable {
    sites: &[
        // Representatives against baseline on 1080p luma / 540p chroma (f16 and f32):
        // centre_tiled -4.8..+11.0%, batched_on -7.7..+16.4% (f32 best -24.0%),
        // groups16 -0.9..+0.0%, groups4 +0.0..+0.3%, walk_uniform +12.2..+17.0%,
        // centre_sliding +24.9..+31.0%
        SitePriority {
            site: COLLAB_FUSED,
            basis: Basis::Measured,
            order: &[
                BASELINE_FAMILY,
                FamilyId("centre_tiled"),
                FamilyId("batched_on"),
                FamilyId("groups16"),
                FamilyId("groups4"),
                FamilyId("walk_uniform"),
                FamilyId("centre_sliding"),
            ],
            skip: &[],
        },
        // Representatives against baseline on 1080p luma / 540p chroma (f16):
        // centre_slidingboxexact -33.1..-15.8%, centre_tiled -4.8..-1.4%,
        // walk_uniform +18.4..+19.2%, centre_sliding +36.5..+51.1%;
        // slidingbox* families +365.7..+387.0% on AGX 32 KiB threadgroup memory
        SitePriority {
            site: COLLAB_SEARCH,
            basis: Basis::Measured,
            order: &[
                BASELINE_FAMILY,
                FamilyId("centre_slidingboxexact"),
                FamilyId("centre_tiled"),
                FamilyId("walk_uniform"),
                FamilyId("centre_sliding"),
                FamilyId("batched_on"),
                FamilyId("centre_stripshared"),
                FamilyId("centre_slidingboxwidew32"),
                FamilyId("centre_slidingboxwide"),
                FamilyId("centre_slidingbox"),
            ],
            skip: &[
                FamilyId("centre_slidingboxwidew32"),
                FamilyId("centre_slidingboxwide"),
                FamilyId("centre_slidingbox"),
            ],
        },
        // shuffle 0% (groups8 1.902 ms luma, 1.327 ms chroma), lds +0.5..+11.1%
        SitePriority {
            site: COLLAB_FILTER,
            basis: Basis::Measured,
            order: &[FamilyId("shuffle"), FamilyId("lds")],
            skip: &[],
        },
        // separable -62.9..-55.4% (32x16_separable), direct 0%
        SitePriority {
            site: NLM_WINDOW,
            basis: Basis::Measured,
            order: &[FamilyId("separable"), FamilyId("direct")],
            skip: &[],
        },
        // thin32x8 -0.1..0.0%, thin32x16 0%
        SitePriority {
            site: NLM_ACCUMULATE,
            basis: Basis::Measured,
            order: &[FamilyId("thin32x8"), FamilyId("thin32x16")],
            skip: &[],
        },
        // wg16x8 -14.7%, wg16x16 0%, subl1 +103.5%, subhist +106.6%
        SitePriority {
            site: FLOW_GUIDE_PREFILTER,
            basis: Basis::Measured,
            order: &[
                FamilyId("wg16x8"),
                FamilyId("wg16x16"),
                FamilyId("subl1"),
                FamilyId("subhist"),
            ],
            skip: &[],
        },
        // sub32 -73.9% (sub32_b4 0.235 ms), wg64_tiled 0% (0.900 ms)
        SitePriority {
            site: FLOW_IC_SUBPIXEL,
            basis: Basis::Measured,
            order: &[FamilyId("sub32"), FamilyId("wg64_tiled"), FamilyId("sub16")],
            skip: &[],
        },
        // sub32 -63.1% (sub32_b4 3.560 ms), wg8x8_tiled -9.4% (8.745 ms), wg16x16 0% (9.647 ms)
        SitePriority {
            site: FLOW_L0_REFINE,
            basis: Basis::Measured,
            order: &[
                FamilyId("sub32"),
                FamilyId("wg8x8_tiled"),
                FamilyId("wg16x16"),
                FamilyId("sub64"),
                FamilyId("sub16"),
            ],
            skip: &[],
        },
        // wg32x8 -0.1%, wg16x16 0%, wg8x8 +0.3%
        SitePriority {
            site: FLOW_PM_L1,
            basis: Basis::Measured,
            order: &[FamilyId("wg32x8"), FamilyId("wg16x16"), FamilyId("wg8x8")],
            skip: &[],
        },
        // wg32x8 -0.5%, wg16x16 0%, wg8x8 +1.0%
        SitePriority {
            site: FLOW_PM_REFINE,
            basis: Basis::Measured,
            order: &[FamilyId("wg32x8"), FamilyId("wg16x16"), FamilyId("wg8x8")],
            skip: &[],
        },
    ],
    // split_search -7.4% (29.92 ms), f32_search -4.8% (30.75 ms), baseline 0% (32.31 ms)
    profiles_basis: Basis::Measured,
    profiles: &[
        PipelineProfile::SplitSearch,
        PipelineProfile::F32Search,
        PipelineProfile::Baseline,
    ],
};

/// Intel GPUs.
const INTEL: PriorityTable = PriorityTable {
    sites: &[
        // No timings, expected order
        SitePriority {
            site: COLLAB_FUSED,
            basis: Basis::Expected,
            order: &[
                BASELINE_FAMILY,
                FamilyId("groups4"),
                FamilyId("centre_tiled"),
                FamilyId("walk_uniform"),
                FamilyId("batched_on"),
                FamilyId("groups16"),
                FamilyId("centre_sliding"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: COLLAB_SEARCH,
            basis: Basis::Expected,
            order: &[
                BASELINE_FAMILY,
                FamilyId("centre_tiled"),
                FamilyId("walk_uniform"),
                FamilyId("batched_on"),
                FamilyId("centre_sliding"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: COLLAB_FILTER,
            basis: Basis::Expected,
            order: &[FamilyId("shuffle"), FamilyId("lds")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: NLM_WINDOW,
            basis: Basis::Expected,
            order: &[FamilyId("separable"), FamilyId("direct")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: NLM_ACCUMULATE,
            basis: Basis::Expected,
            order: &[FamilyId("thin32x8"), FamilyId("thin32x16")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_GUIDE_PREFILTER,
            basis: Basis::Expected,
            order: &[
                FamilyId("subhist"),
                FamilyId("subl1"),
                FamilyId("wg16x8"),
                FamilyId("wg16x16"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_IC_SUBPIXEL,
            basis: Basis::Expected,
            order: &[FamilyId("sub16"), FamilyId("sub32"), FamilyId("wg64_tiled")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_L0_REFINE,
            basis: Basis::Expected,
            order: &[
                FamilyId("sub16"),
                FamilyId("sub32"),
                FamilyId("sub64"),
                FamilyId("wg8x8_tiled"),
                FamilyId("wg16x16"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_PM_L1,
            basis: Basis::Expected,
            order: &[FamilyId("wg32x8"), FamilyId("wg16x16"), FamilyId("wg8x8")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_PM_REFINE,
            basis: Basis::Expected,
            order: &[FamilyId("wg32x8"), FamilyId("wg16x16"), FamilyId("wg8x8")],
            skip: &[],
        },
    ],
    // No timings, expected order
    profiles_basis: Basis::Expected,
    profiles: &[
        PipelineProfile::SplitSearch,
        PipelineProfile::Baseline,
        PipelineProfile::F32Search,
    ],
};

/// The table for a device of `class` on `backend`.
pub fn priority_for(class: DeviceClass, _backend: &str) -> &'static PriorityTable {
    match class {
        DeviceClass::Amd => &AMD_VULKAN,
        DeviceClass::Nvidia => &NVIDIA,
        DeviceClass::NvidiaPreVolta { .. } => &NVIDIA_PRE_VOLTA,
        DeviceClass::Apple => &APPLE,
        DeviceClass::Intel => &INTEL,
        DeviceClass::Unknown => PriorityTable::neutral(),
    }
}
