use super::family::{BASELINE_FAMILY, FamilyId};
use super::legality::DeviceClass;
use super::plan::PipelineProfile;

const COLLAB_FUSED: &str = "collab_fused";
const COLLAB_SEARCH: &str = "collab_search";
const COLLAB_FILTER: &str = "collab_filter";
const NLM_WINDOW: &str = "nlm_window";
const NLM_ACCUMULATE: &str = "nlm_accumulate";
const MOTION_COARSE: &str = "motion_coarse";
const MOTION_LEVEL1: &str = "motion_level1";
const MOTION_LEVEL2: &str = "motion_level2";
const MOTION_LEVEL3: &str = "motion_level3";
const MOTION_QUICK_SEARCH: &str = "motion_quick_search";
const MOTION_RECALCULATE: &str = "motion_recalculate";
const MOTION_SUBPIXEL: &str = "motion_subpixel";

/// Where a table entry's order comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    /// Timings taken on a device of the class.
    Measured,
    /// What the class's architecture suggests, with no timings behind it.
    Expected,
}

/// The order one site's families are timed in, and the families left out by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SitePriority {
    pub site: &'static str,
    pub basis: Basis,
    /// The most likely winner first.
    pub order: &'static [FamilyId],
    pub skip: &'static [FamilyId],
}

/// The family and pipeline profile order for one device class on one backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PriorityTable {
    pub sites: &'static [SitePriority],
    /// Where the profile order comes from.
    pub profiles_basis: Basis,
    /// The fastest profile first.
    pub profiles: &'static [PipelineProfile],
}

/// Unknown devices.
const NEUTRAL: PriorityTable = PriorityTable {
    sites: &[],
    profiles_basis: Basis::Expected,
    profiles: &PipelineProfile::ALL,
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
            site: MOTION_COARSE,
            basis: Basis::Expected,
            order: &[
                FamilyId("coarse_f32_baseline"),
                FamilyId("warp32_half2_g10"),
                FamilyId("warp32_half2_g5"),
                FamilyId("warp32_f32_g5"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_LEVEL1,
            basis: Basis::Expected,
            order: &[
                FamilyId("wide_128_default"),
                FamilyId("warp32_f16"),
                FamilyId("warp32_f32"),
                FamilyId("wide_128_f32"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_LEVEL2,
            basis: Basis::Expected,
            order: &[
                FamilyId("fine_128_single_blk"),
                FamilyId("warp32_t64_5wide"),
                FamilyId("warp32_t32_5wide"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_LEVEL3,
            basis: Basis::Expected,
            order: &[
                FamilyId("fine_64_single_blk"),
                FamilyId("warp32_5wide"),
                FamilyId("warp32_c25"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_QUICK_SEARCH,
            basis: Basis::Expected,
            order: &[
                FamilyId("quick_128_global"),
                FamilyId("warp32_7wide"),
                FamilyId("warp32_c49"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_RECALCULATE,
            basis: Basis::Expected,
            order: &[
                FamilyId("recalc_64_pair"),
                FamilyId("warp32_5wide"),
                FamilyId("warp32_c25"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_SUBPIXEL,
            basis: Basis::Expected,
            order: &[FamilyId("single_tile_256"), FamilyId("warp32_dual_tile")],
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
                FamilyId("centre_slidingboxtiled"),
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
        NVIDIA_MOTION_COARSE,
        NVIDIA_MOTION_LEVEL1,
        NVIDIA_MOTION_LEVEL2,
        NVIDIA_MOTION_LEVEL3,
        NVIDIA_MOTION_QUICK_SEARCH,
        NVIDIA_MOTION_RECALCULATE,
        NVIDIA_MOTION_SUBPIXEL,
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

// No timings, expected order
const NVIDIA_MOTION_COARSE: SitePriority = SitePriority {
    site: MOTION_COARSE,
    basis: Basis::Expected,
    order: &[
        FamilyId("warp32_half2_g5"),
        FamilyId("warp32_half2_g10"),
        FamilyId("warp32_f32_g5"),
        FamilyId("coarse_f32_baseline"),
    ],
    skip: &[],
};

// No timings, expected order
const NVIDIA_MOTION_LEVEL1: SitePriority = SitePriority {
    site: MOTION_LEVEL1,
    basis: Basis::Expected,
    order: &[
        FamilyId("warp32_f32"),
        FamilyId("warp32_f16"),
        FamilyId("wide_128_f32"),
        FamilyId("wide_128_default"),
    ],
    skip: &[],
};

// No timings, expected order
const NVIDIA_MOTION_LEVEL2: SitePriority = SitePriority {
    site: MOTION_LEVEL2,
    basis: Basis::Expected,
    order: &[
        FamilyId("warp32_t64_5wide"),
        FamilyId("warp32_t32_5wide"),
        FamilyId("fine_128_single_blk"),
    ],
    skip: &[],
};

// No timings, expected order
const NVIDIA_MOTION_LEVEL3: SitePriority = SitePriority {
    site: MOTION_LEVEL3,
    basis: Basis::Expected,
    order: &[
        FamilyId("warp32_5wide"),
        FamilyId("warp32_c25"),
        FamilyId("fine_64_single_blk"),
    ],
    skip: &[],
};

// No timings, expected order
const NVIDIA_MOTION_QUICK_SEARCH: SitePriority = SitePriority {
    site: MOTION_QUICK_SEARCH,
    basis: Basis::Expected,
    order: &[
        FamilyId("warp32_7wide"),
        FamilyId("warp32_c49"),
        FamilyId("quick_128_global"),
    ],
    skip: &[],
};

// No timings, expected order
const NVIDIA_MOTION_RECALCULATE: SitePriority = SitePriority {
    site: MOTION_RECALCULATE,
    basis: Basis::Expected,
    order: &[
        FamilyId("warp32_5wide"),
        FamilyId("warp32_c25"),
        FamilyId("recalc_64_pair"),
    ],
    skip: &[],
};

// No timings, expected order
const NVIDIA_MOTION_SUBPIXEL: SitePriority = SitePriority {
    site: MOTION_SUBPIXEL,
    basis: Basis::Expected,
    order: &[FamilyId("warp32_dual_tile"), FamilyId("single_tile_256")],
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
            site: MOTION_COARSE,
            basis: Basis::Expected,
            order: &[
                FamilyId("coarse_f32_baseline"),
                FamilyId("warp32_f32_g5"),
                FamilyId("warp32_half2_g5"),
                FamilyId("warp32_half2_g10"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_LEVEL1,
            basis: Basis::Expected,
            order: &[
                FamilyId("wide_128_default"),
                FamilyId("wide_128_f32"),
                FamilyId("warp32_f32"),
                FamilyId("warp32_f16"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_LEVEL2,
            basis: Basis::Expected,
            order: &[
                FamilyId("fine_128_single_blk"),
                FamilyId("warp32_t64_5wide"),
                FamilyId("warp32_t32_5wide"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_LEVEL3,
            basis: Basis::Expected,
            order: &[
                FamilyId("fine_64_single_blk"),
                FamilyId("warp32_5wide"),
                FamilyId("warp32_c25"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_QUICK_SEARCH,
            basis: Basis::Expected,
            order: &[
                FamilyId("quick_128_global"),
                FamilyId("warp32_7wide"),
                FamilyId("warp32_c49"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_RECALCULATE,
            basis: Basis::Expected,
            order: &[
                FamilyId("recalc_64_pair"),
                FamilyId("warp32_5wide"),
                FamilyId("warp32_c25"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_SUBPIXEL,
            basis: Basis::Expected,
            order: &[FamilyId("single_tile_256"), FamilyId("warp32_dual_tile")],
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
            site: MOTION_COARSE,
            basis: Basis::Expected,
            order: &[
                FamilyId("coarse_f32_baseline"),
                FamilyId("warp32_half2_g10"),
                FamilyId("warp32_half2_g5"),
                FamilyId("warp32_f32_g5"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_LEVEL1,
            basis: Basis::Expected,
            order: &[
                FamilyId("wide_128_default"),
                FamilyId("warp32_f16"),
                FamilyId("warp32_f32"),
                FamilyId("wide_128_f32"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_LEVEL2,
            basis: Basis::Expected,
            order: &[
                FamilyId("fine_128_single_blk"),
                FamilyId("warp32_t64_5wide"),
                FamilyId("warp32_t32_5wide"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_LEVEL3,
            basis: Basis::Expected,
            order: &[
                FamilyId("fine_64_single_blk"),
                FamilyId("warp32_5wide"),
                FamilyId("warp32_c25"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_QUICK_SEARCH,
            basis: Basis::Expected,
            order: &[
                FamilyId("quick_128_global"),
                FamilyId("warp32_7wide"),
                FamilyId("warp32_c49"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_RECALCULATE,
            basis: Basis::Expected,
            order: &[
                FamilyId("recalc_64_pair"),
                FamilyId("warp32_5wide"),
                FamilyId("warp32_c25"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_SUBPIXEL,
            basis: Basis::Expected,
            order: &[FamilyId("single_tile_256"), FamilyId("warp32_dual_tile")],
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
            site: MOTION_COARSE,
            basis: Basis::Expected,
            order: &[
                FamilyId("coarse_f32_baseline"),
                FamilyId("warp32_f32_g5"),
                FamilyId("warp32_half2_g5"),
                FamilyId("warp32_half2_g10"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_LEVEL1,
            basis: Basis::Expected,
            order: &[
                FamilyId("wide_128_default"),
                FamilyId("wide_128_f32"),
                FamilyId("warp32_f32"),
                FamilyId("warp32_f16"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_LEVEL2,
            basis: Basis::Expected,
            order: &[
                FamilyId("fine_128_single_blk"),
                FamilyId("warp32_t64_5wide"),
                FamilyId("warp32_t32_5wide"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_LEVEL3,
            basis: Basis::Expected,
            order: &[
                FamilyId("fine_64_single_blk"),
                FamilyId("warp32_5wide"),
                FamilyId("warp32_c25"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_QUICK_SEARCH,
            basis: Basis::Expected,
            order: &[
                FamilyId("quick_128_global"),
                FamilyId("warp32_7wide"),
                FamilyId("warp32_c49"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_RECALCULATE,
            basis: Basis::Expected,
            order: &[
                FamilyId("recalc_64_pair"),
                FamilyId("warp32_5wide"),
                FamilyId("warp32_c25"),
            ],
            skip: &[],
        },
        // No timings, expected order
        SitePriority {
            site: MOTION_SUBPIXEL,
            basis: Basis::Expected,
            order: &[FamilyId("single_tile_256"), FamilyId("warp32_dual_tile")],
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

impl PriorityTable {
    /// The table that keeps declaration order and skips nothing.
    pub fn neutral() -> &'static PriorityTable {
        &NEUTRAL
    }
}

/// The table for a device of `class` on `backend`.
pub fn priority_for(class: DeviceClass, _backend: &str) -> &'static PriorityTable {
    match class {
        DeviceClass::Amd => &AMD_VULKAN,
        DeviceClass::Nvidia => &NVIDIA,
        DeviceClass::NvidiaPreVolta { .. } => &NVIDIA_PRE_VOLTA,
        DeviceClass::Apple => &APPLE,
        DeviceClass::Intel => &INTEL,
        DeviceClass::Unknown => &NEUTRAL,
    }
}

/// `families` in the order `table` gives `site`.
///
/// Families the table does not list follow in the order `families` holds them.
pub fn family_order(table: &PriorityTable, site: &str, families: &[FamilyId]) -> Vec<FamilyId> {
    let listed = site_priority(table, site).map_or(&[][..], |priority| priority.order);
    let mut ordered: Vec<FamilyId> = listed
        .iter()
        .copied()
        .filter(|family| families.contains(family))
        .collect();

    let unlisted = families.iter().copied().filter(|family| !listed.contains(family));
    ordered.extend(unlisted);

    ordered
}

/// The families `table` leaves out at `site` by default.
pub fn skipped(table: &PriorityTable, site: &str) -> &'static [FamilyId] {
    site_priority(table, site).map_or(&[], |priority| priority.skip)
}

fn site_priority(table: &PriorityTable, site: &str) -> Option<&'static SitePriority> {
    table.sites.iter().find(|priority| priority.site == site)
}
