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
        // Representatives against the fastest candidate on luma: centre_tiled +2.9%,
        // groups4 +10.8%, groups16 +11.4%, batched_on +25.8%,
        // centre_sliding +27.0%, walk_uniform +84.3%
        SitePriority {
            site: COLLAB_FUSED,
            basis: Basis::Measured,
            order: &[
                BASELINE_FAMILY,
                FamilyId("centre_tiled"),
                FamilyId("groups4"),
                FamilyId("groups16"),
                FamilyId("batched_on"),
                FamilyId("centre_sliding"),
                FamilyId("walk_uniform"),
            ],
            skip: &[],
        },
        // Representatives against the fastest candidate on luma: centre_tiled +1.4%,
        // centre_sliding +31.5%, batched_on +31.8%, walk_uniform +95.6%
        SitePriority {
            site: COLLAB_SEARCH,
            basis: Basis::Measured,
            order: &[
                BASELINE_FAMILY,
                FamilyId("centre_tiled"),
                FamilyId("centre_sliding"),
                FamilyId("batched_on"),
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
                FamilyId("subl1"),
                FamilyId("subhist"),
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
            order: &[FamilyId("wg16x16"), FamilyId("wg32x8"), FamilyId("wg8x8")],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: FLOW_PM_REFINE,
            basis: Basis::Expected,
            order: &[FamilyId("wg16x16"), FamilyId("wg32x8"), FamilyId("wg8x8")],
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
