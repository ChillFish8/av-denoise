use std::sync::LazyLock;

#[cfg(any(feature = "vulkan", feature = "metal"))]
use av_gpu_client::tune::{
    CompareResult,
    DeviceLimits,
    FidelityClass,
    Legality,
    SiteKey,
    VariantSite,
    supports_exact_subgroup,
};
use av_gpu_client::tune::{
    Dimension,
    DimensionFamilies,
    DimensionValue,
    Families,
    FamilyId,
    Fidelity,
    FlatFamily,
    LaunchShape,
    SiteCandidate,
};

use super::collab::{
    BATCHED_DIMENSION,
    BATCHED_OPTIONS,
    CollabShape,
    CollabValues,
    WALK_DIMENSION,
    WALK_OPTIONS,
    collab_key_builder,
    variant_name,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::collab::{
    CollabInputs,
    CollabOutputs,
    clear_collab_outputs,
    read_collab_planes,
    scratch_collab_outputs,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::collab_search_verify::{SearchVerifyContext, search_tie_margin, verify_search_members};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::CollabClientExt;
use crate::collab::SEARCH_GROUPS;
use crate::collab::constants::{Centre, CollabVariant, FilterTranspose, GROUP_LANES, MEMBER_WORDS};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::constants::{
    SLIDING_BOX_EXACT_THREADS,
    SLIDING_BOX_WIDE_THREADS,
    SLIDING_BOX_WIDE_W64_THREADS,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::entries::{
    CollabEntryKey,
    CollabKind,
    RadiusBucket,
    SearchType,
    collab_entry_name,
    collab_entry_shared_bytes,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::filter::{CollabFilterLaunch, filter_kernel, filter_spec};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::search::{CollabSearchLaunch, search_kernel, search_spec};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::zero_words;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, WORD_BYTES};

/// The collab search kernel.
pub const COLLAB_SEARCH: &str = "collab_search";
/// The collab filter kernel.
pub const COLLAB_FILTER: &str = "collab_filter";

/// Centre sources the split search kernel builds, the global baseline first.
const SEARCH_CENTRE_OPTIONS: [Centre; 9] = [
    Centre::Global,
    Centre::Tiled,
    Centre::Sliding,
    Centre::StripShared,
    Centre::SlidingBox,
    Centre::SlidingBoxWide,
    Centre::SlidingBoxWideW32,
    Centre::SlidingBoxWideW64,
    Centre::SlidingBoxExact,
];

/// Whether a centre and batched combination is built by the split search kernel.
const fn builds_search(centre: Centre, batched: bool) -> bool {
    let unbatched_only = matches!(
        centre,
        Centre::Sliding
            | Centre::StripShared
            | Centre::SlidingBox
            | Centre::SlidingBoxWide
            | Centre::SlidingBoxWideW32
            | Centre::SlidingBoxWideW64
            | Centre::SlidingBoxExact
    );
    !(unbatched_only && batched)
}

const fn count_search_variants() -> usize {
    let mut count = 0;
    let mut centre_index = 0;

    while centre_index < SEARCH_CENTRE_OPTIONS.as_slice().len() {
        let mut batched_index = 0;

        while batched_index < BATCHED_OPTIONS.as_slice().len() {
            let centre = SEARCH_CENTRE_OPTIONS[centre_index];
            let batched = BATCHED_OPTIONS[batched_index];
            if builds_search(centre, batched) {
                count += 1;
            }

            batched_index += 1;
        }

        centre_index += 1;
    }

    count * WALK_OPTIONS.as_slice().len()
}

/// How many search variants exist at 8 groups per cube.
pub const SEARCH_VARIANT_COUNT: usize = count_search_variants();

const fn search_variants() -> [SearchVariant; SEARCH_VARIANT_COUNT] {
    let mut variants = [SearchVariant(CollabVariant::BASELINE); SEARCH_VARIANT_COUNT];
    let mut next = 0;
    let mut walk_index = 0;

    while walk_index < WALK_OPTIONS.as_slice().len() {
        let mut centre_index = 0;

        while centre_index < SEARCH_CENTRE_OPTIONS.as_slice().len() {
            let mut batched_index = 0;

            while batched_index < BATCHED_OPTIONS.as_slice().len() {
                let centre = SEARCH_CENTRE_OPTIONS[centre_index];
                let batched = BATCHED_OPTIONS[batched_index];

                if builds_search(centre, batched) {
                    variants[next] = SearchVariant(CollabVariant {
                        groups: SEARCH_GROUPS,
                        walk: WALK_OPTIONS[walk_index],
                        centre,
                        batched,
                    });
                    next += 1;
                }

                batched_index += 1;
            }

            centre_index += 1;
        }

        walk_index += 1;
    }

    variants
}

// Keeps the default baseline first.
const _: () = assert!(
    SEARCH_VARIANTS[0].0.groups == CollabVariant::BASELINE.groups
        && SEARCH_VARIANTS[0].0.walk as u8 == CollabVariant::BASELINE.walk as u8
        && SEARCH_VARIANTS[0].0.centre as u8 == CollabVariant::BASELINE.centre as u8
        && SEARCH_VARIANTS[0].0.batched == CollabVariant::BASELINE.batched,
    "the first listed search variant must be CollabVariant::BASELINE"
);

/// Every search variant, baseline first.
pub const SEARCH_VARIANTS: [SearchVariant; SEARCH_VARIANT_COUNT] = search_variants();

/// Every search variant's stored name, in [SEARCH_VARIANTS] order.
static SEARCH_NAMES: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    SEARCH_VARIANTS
        .iter()
        .map(|&variant| {
            let name = variant_name(variant.0);
            let leaked: &'static str = name.leak();
            leaked
        })
        .collect()
});

/// One centre source family per entry of [SEARCH_CENTRE_OPTIONS].
const SEARCH_CENTRE_DIMENSION: Dimension = Dimension {
    name: "centre",
    values: &[
        DimensionValue {
            id: FamilyId("centre_global"),
        },
        DimensionValue {
            id: FamilyId("centre_tiled"),
        },
        DimensionValue {
            id: FamilyId("centre_sliding"),
        },
        DimensionValue {
            id: FamilyId("centre_stripshared"),
        },
        DimensionValue {
            id: FamilyId("centre_slidingbox"),
        },
        DimensionValue {
            id: FamilyId("centre_slidingboxwide"),
        },
        DimensionValue {
            id: FamilyId("centre_slidingboxwidew32"),
        },
        DimensionValue {
            id: FamilyId("centre_slidingboxwidew64"),
        },
        DimensionValue {
            id: FamilyId("centre_slidingboxexact"),
        },
    ],
};

/// The collab dimensions the search varies, which leave out the group count.
const SEARCH_DIMENSIONS: &[Dimension] = &[SEARCH_CENTRE_DIMENSION, BATCHED_DIMENSION, WALK_DIMENSION];

const _: () = assert!(
    SEARCH_CENTRE_DIMENSION.values.len() == SEARCH_CENTRE_OPTIONS.as_slice().len(),
    "search centre dimension must have one family per option"
);

fn search_option_index<T: PartialEq>(options: &[T], option: &T) -> usize {
    let position = options.iter().position(|candidate| candidate == option);
    position.expect("every search variant takes listed options")
}

fn search_value_of(variant: SearchVariant, dimension: usize) -> usize {
    match dimension {
        0 => search_option_index(&SEARCH_CENTRE_OPTIONS, &variant.0.centre),
        1 => search_option_index(&BATCHED_OPTIONS, &variant.0.batched),
        2 => search_option_index(&WALK_OPTIONS, &variant.0.walk),
        _ => panic!("search has three dimensions"),
    }
}

/// The search variant with the given centre, batched and walk option indices, or `None` if the kernel
/// does not build it.
fn search_compose(values: &[usize]) -> Option<SearchVariant> {
    let &[centre, batched, walk] = values else {
        panic!("a search variant takes three option indices");
    };

    let centre = SEARCH_CENTRE_OPTIONS[centre];
    let batched = BATCHED_OPTIONS[batched];
    if !builds_search(centre, batched) {
        return None;
    }

    let variant = CollabVariant {
        groups: SEARCH_GROUPS,
        walk: WALK_OPTIONS[walk],
        centre,
        batched,
    };

    Some(SearchVariant(variant))
}

/// One way to run the search kernel, a collab variant at 8 groups per cube.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchVariant(pub CollabVariant);

impl SiteCandidate for SearchVariant {
    const SITE: &'static str = COLLAB_SEARCH;
    const ALL: &'static [Self] = &SEARCH_VARIANTS;

    fn name(self) -> &'static str {
        let position = SEARCH_VARIANTS.iter().position(|&variant| variant == self);
        let index = position.expect("every search candidate is a listed variant");
        SEARCH_NAMES[index]
    }

    fn fidelity(self) -> Fidelity {
        if matches!(
            self.0.centre,
            Centre::SlidingBox
                | Centre::SlidingBoxWide
                | Centre::SlidingBoxWideW32
                | Centre::SlidingBoxWideW64
        ) {
            Fidelity::Rounding {
                min_psnr: 80.0,
                max_abs: 1e-3,
            }
        } else {
            Fidelity::Exact
        }
    }

    fn families() -> Families<Self> {
        Families::Dimensions(DimensionFamilies {
            dimensions: SEARCH_DIMENSIONS,
            value_of: search_value_of,
            compose: search_compose,
        })
    }
}

/// How many reference patches one filter cube handles and how it transposes 8x8 blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterCandidate {
    Groups8,
    Groups4,
    Groups16,
    Groups8Lds,
    Groups4Lds,
    Groups16Lds,
}

impl FilterCandidate {
    pub fn groups(self) -> u32 {
        match self {
            FilterCandidate::Groups8 | FilterCandidate::Groups8Lds => 8,
            FilterCandidate::Groups4 | FilterCandidate::Groups4Lds => 4,
            FilterCandidate::Groups16 | FilterCandidate::Groups16Lds => 16,
        }
    }

    pub fn transpose(self) -> FilterTranspose {
        match self {
            FilterCandidate::Groups8 | FilterCandidate::Groups4 | FilterCandidate::Groups16 => {
                FilterTranspose::Shuffle
            },
            FilterCandidate::Groups8Lds | FilterCandidate::Groups4Lds | FilterCandidate::Groups16Lds => {
                FilterTranspose::Lds
            },
        }
    }
}

const FILTER_CANDIDATES: [FilterCandidate; 6] = [
    FilterCandidate::Groups8,
    FilterCandidate::Groups4,
    FilterCandidate::Groups16,
    FilterCandidate::Groups8Lds,
    FilterCandidate::Groups4Lds,
    FilterCandidate::Groups16Lds,
];

/// Two transpose families, each grouping its three workgroup sizes.
const FILTER_FAMILIES: &[FlatFamily<FilterCandidate>] = &[
    FlatFamily {
        id: FamilyId("shuffle"),
        representative: FilterCandidate::Groups8,
        members: &[
            FilterCandidate::Groups8,
            FilterCandidate::Groups4,
            FilterCandidate::Groups16,
        ],
    },
    FlatFamily {
        id: FamilyId("lds"),
        representative: FilterCandidate::Groups8Lds,
        members: &[
            FilterCandidate::Groups8Lds,
            FilterCandidate::Groups4Lds,
            FilterCandidate::Groups16Lds,
        ],
    },
];

impl SiteCandidate for FilterCandidate {
    const SITE: &'static str = COLLAB_FILTER;
    const ALL: &'static [Self] = &FILTER_CANDIDATES;

    fn name(self) -> &'static str {
        match self {
            FilterCandidate::Groups8 => "groups8",
            FilterCandidate::Groups4 => "groups4",
            FilterCandidate::Groups16 => "groups16",
            FilterCandidate::Groups8Lds => "groups8_lds",
            FilterCandidate::Groups4Lds => "groups4_lds",
            FilterCandidate::Groups16Lds => "groups16_lds",
        }
    }

    fn fidelity(self) -> Fidelity {
        Fidelity::Exact
    }

    fn families() -> Families<Self> {
        Families::Flat(FILTER_FAMILIES)
    }
}

/// The member buffer a rust-gpu search writes and a filter reads.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone)]
pub struct SearchOutputs {
    /// Member buffer holding [MEMBER_WORDS] words per reference patch.
    pub members: GpuBuffer,
    /// Reference patches, [MEMBER_WORDS] words each.
    pub refs: usize,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl SearchOutputs {
    /// Allocates a member buffer for `refs` references, zeroed on the GPU.
    pub fn zeroed(client: &GpuClient, refs: usize) -> Result<Self, GpuError> {
        let words = (refs * MEMBER_WORDS as usize).max(1);
        let bytes = words as u64 * WORD_BYTES;
        let members = client.alloc(bytes)?;
        let whole = members.whole();
        zero_words(client, whole)?;

        Ok(Self { members, refs })
    }
}

/// One `collab_search` pass on [GpuClient](crate::gpu::GpuClient).
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone)]
pub struct CollabSearchSite {
    /// The rust-gpu client the site launches on.
    pub client: GpuClient,
    /// Input buffers for the pass.
    pub inputs: CollabInputs,
    /// Runtime scalar parameters for the pass.
    pub values: CollabValues,
    /// Compile-time geometry and switches for the pass.
    pub shape: CollabShape,
    /// Output member buffer.
    pub outputs: SearchOutputs,
    /// Radius bucket covering `shape.spatial_radius`.
    bucket: RadiusBucket,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl CollabSearchSite {
    /// Validates `shape.spatial_radius` against the radius buckets and builds a
    /// [CollabSearchSite].
    pub fn new(
        client: GpuClient,
        inputs: CollabInputs,
        values: CollabValues,
        shape: CollabShape,
        outputs: SearchOutputs,
    ) -> Result<Self, GpuError> {
        let bucket = RadiusBucket::for_radius(shape.spatial_radius)?;

        Ok(Self {
            client,
            inputs,
            values,
            shape,
            outputs,
            bucket,
        })
    }

    fn search_type(&self) -> SearchType {
        if self.shape.f16_search {
            SearchType::F16
        } else {
            SearchType::F32
        }
    }

    fn entry_key(&self, candidate: SearchVariant) -> CollabEntryKey {
        match candidate.0.centre {
            Centre::StripShared => CollabEntryKey {
                kind: CollabKind::SearchStrip,
                groups: SEARCH_GROUPS,
                channels: self.shape.channels,
                search: self.search_type(),
                tiled: false,
                bucket: None,
            },
            Centre::SlidingBox => CollabEntryKey {
                kind: CollabKind::SearchBox,
                groups: SEARCH_GROUPS,
                channels: self.shape.channels,
                search: self.search_type(),
                tiled: false,
                bucket: None,
            },
            Centre::SlidingBoxWide => CollabEntryKey {
                kind: CollabKind::SearchBoxWide,
                groups: SEARCH_GROUPS,
                channels: self.shape.channels,
                search: self.search_type(),
                tiled: false,
                bucket: Some(self.bucket),
            },
            Centre::SlidingBoxWideW32 => CollabEntryKey {
                kind: CollabKind::SearchBoxWideW32,
                groups: SEARCH_GROUPS,
                channels: self.shape.channels,
                search: self.search_type(),
                tiled: false,
                bucket: Some(self.bucket),
            },
            Centre::SlidingBoxWideW64 => CollabEntryKey {
                kind: CollabKind::SearchBoxWideW64,
                groups: SEARCH_GROUPS,
                channels: self.shape.channels,
                search: self.search_type(),
                tiled: false,
                bucket: Some(self.bucket),
            },
            Centre::SlidingBoxExact => CollabEntryKey {
                kind: CollabKind::SearchBoxExact,
                groups: SEARCH_GROUPS,
                channels: self.shape.channels,
                search: self.search_type(),
                tiled: false,
                bucket: Some(self.bucket),
            },
            Centre::Global | Centre::Tiled | Centre::Sliding => {
                let tiled = candidate.0.centre == Centre::Tiled;
                let bucket = if tiled || self.shape.channels == 1 {
                    Some(self.bucket)
                } else {
                    None
                };

                CollabEntryKey {
                    kind: CollabKind::Search,
                    groups: SEARCH_GROUPS,
                    channels: self.shape.channels,
                    search: self.search_type(),
                    tiled,
                    bucket,
                }
            },
        }
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl VariantSite for CollabSearchSite {
    type Candidate = SearchVariant;
    type Outputs = SearchOutputs;

    const PRESCREEN: bool = true;

    fn client(&self) -> &GpuClient {
        &self.client
    }

    fn key(&self) -> SiteKey {
        let shape = &self.shape;
        let builder = collab_key_builder(COLLAB_SEARCH, shape)
            .param("f16", u8::from(shape.f16_search))
            .param("grain", u8::from(shape.grain_matching));

        builder.build()
    }

    fn shape(&self, candidate: SearchVariant) -> LaunchShape {
        let lanes = match candidate.0.centre {
            Centre::SlidingBoxWide | Centre::SlidingBoxWideW32 => SLIDING_BOX_WIDE_THREADS,
            Centre::SlidingBoxWideW64 => SLIDING_BOX_WIDE_W64_THREADS,
            Centre::SlidingBoxExact => SLIDING_BOX_EXACT_THREADS,
            _ => candidate.0.lanes(),
        };

        LaunchShape { x: lanes, y: 1 }
    }

    fn shared_bytes(&self, candidate: SearchVariant) -> usize {
        let key = self.entry_key(candidate);
        collab_entry_shared_bytes(key)
    }

    fn min_plane_size(&self, candidate: SearchVariant) -> u32 {
        match candidate.0.centre {
            Centre::SlidingBox | Centre::SlidingBoxWide => 1,
            Centre::SlidingBoxExact => 16,
            Centre::SlidingBoxWideW32 => 32,
            Centre::SlidingBoxWideW64 => 64,
            _ => GROUP_LANES,
        }
    }

    fn entry(&self, candidate: SearchVariant) -> &'static KernelEntry {
        let search = self.search_type();
        let found = search_kernel(self.shape.channels, self.shape.spatial_radius, search, candidate);
        found.expect("legal collab_search candidate has an emitted entry")
    }

    fn spec(&self, candidate: SearchVariant) -> Vec<u32> {
        let entry = self.entry(candidate);
        search_spec(entry, &self.shape, candidate)
    }

    fn launch(&self, candidate: SearchVariant, outputs: &SearchOutputs) -> Result<(), GpuError> {
        let inputs = &self.inputs;
        let values = &self.values;
        let shape = &self.shape;
        let launch = CollabSearchLaunch {
            ring: &inputs.ring,
            search_ring: inputs.search_ring.as_ref(),
            mv_field: &inputs.mv_field,
            confidence: &inputs.confidence,
            neighbour_slots: &inputs.neighbour_slots,
            grain_autocov: inputs.grain_autocov.as_ref(),
            members: &outputs.members,
            centre_slot: values.centre_slot,
            c_min: values.c_min,
            radius: shape.radius,
            grid_frames: shape.grid_frames,
            mv_stride: shape.mv_stride,
            conf_stride: shape.conf_stride,
            blk_step: shape.blk_step,
            blksize: shape.blksize,
            blocks_x: shape.blocks_x,
            blocks_y: shape.blocks_y,
            width: shape.width,
            height: shape.height,
            channels: shape.channels,
            spatial_radius: shape.spatial_radius,
        };

        self.client.run_collab_search(&launch, candidate)
    }

    fn real_outputs(&self) -> SearchOutputs {
        self.outputs.clone()
    }

    fn scratch_outputs(&self) -> Result<SearchOutputs, GpuError> {
        SearchOutputs::zeroed(&self.client, self.outputs.refs)
    }

    fn clear_outputs(&self, outputs: &SearchOutputs) -> Result<(), GpuError> {
        let whole = outputs.members.whole();
        zero_words(&self.client, whole)
    }

    fn read_planes(&self, outputs: &SearchOutputs) -> Result<Vec<Vec<f32>>, GpuError> {
        let members: Vec<f32> = self.client.read(&outputs.members)?;
        Ok(vec![members])
    }

    fn verify_candidate(
        &self,
        candidate: SearchVariant,
        baseline_outputs: &SearchOutputs,
        candidate_outputs: &SearchOutputs,
    ) -> Result<CompareResult, GpuError> {
        let baseline_members: Vec<u32> = self.client.read(&baseline_outputs.members)?;
        let candidate_members: Vec<u32> = self.client.read(&candidate_outputs.members)?;

        if candidate.fidelity().class() == FidelityClass::Exact {
            if baseline_members == candidate_members {
                return Ok(CompareResult::Pass);
            }

            return Ok(CompareResult::Fail(
                "members buffer is not bit identical".to_string(),
            ));
        }

        if baseline_members == candidate_members {
            return Ok(CompareResult::Pass);
        }

        let ring: Vec<f32> = self.client.read(&self.inputs.ring)?;
        let neighbour_slots: Vec<u32> = self.client.read(&self.inputs.neighbour_slots)?;
        let grain_autocov = match self.inputs.grain_autocov.as_ref() {
            Some(buffer) if self.shape.grain_matching => {
                let table: Vec<f32> = self.client.read(buffer)?;
                Some(table)
            },
            _ => None,
        };

        let context = SearchVerifyContext {
            ring: &ring,
            neighbour_slots: &neighbour_slots,
            grain_autocov: grain_autocov.as_deref(),
            centre_slot: self.values.centre_slot,
            width: self.shape.width,
            height: self.shape.height,
            channels: self.shape.channels,
            radius: self.shape.radius,
            grid_frames: self.shape.grid_frames,
            f16_search: self.shape.f16_search,
            tie_margin: search_tie_margin(self.shape.f16_search),
        };
        let verdict = verify_search_members(&baseline_members, &candidate_members, &context);

        Ok(verdict)
    }

    fn baseline(&self) -> SearchVariant {
        let variant = CollabVariant::baseline_for(self.shape.uniform_walk_only);
        SearchVariant(variant)
    }

    fn legal(&self, candidate: SearchVariant, limits: &DeviceLimits, legality: &Legality) -> bool {
        let uniform_only = self.shape.uniform_walk_only || legality.uniform_walk_only;
        if !candidate.0.runs_where(uniform_only) {
            return false;
        }

        let f16_allowed = !self.shape.f16_search || (limits.supports_f16_search() && legality.f16_search);
        if !f16_allowed {
            return false;
        }

        // Two-column exact wide search exchanges four lanes within a 16-lane row.
        let subgroup_allowed = match candidate.0.centre {
            Centre::SlidingBoxExact => limits.plane_size_min >= 16,
            Centre::SlidingBoxWideW32 => supports_exact_subgroup(limits, 32),
            Centre::SlidingBoxWideW64 => supports_exact_subgroup(limits, 64),
            _ => true,
        };
        if !subgroup_allowed {
            return false;
        }

        let key = self.entry_key(candidate);
        collab_entry_name(key).is_ok()
    }
}

/// One `collab_filter` pass on [GpuClient](crate::gpu::GpuClient).
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone)]
pub struct CollabFilterSite {
    /// The rust-gpu client the site launches on.
    pub client: GpuClient,
    /// Input buffers for the pass.
    pub inputs: CollabInputs,
    /// Member buffer written by the search, [MEMBER_WORDS] words per reference.
    pub members: GpuBuffer,
    /// Runtime scalar parameters for the pass.
    pub values: CollabValues,
    /// Compile-time geometry and switches for the pass.
    pub shape: CollabShape,
    /// Output accumulator and group-weight buffers.
    pub outputs: CollabOutputs,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl VariantSite for CollabFilterSite {
    type Candidate = FilterCandidate;
    type Outputs = CollabOutputs;

    fn client(&self) -> &GpuClient {
        &self.client
    }

    fn key(&self) -> SiteKey {
        let shape = &self.shape;
        let builder = collab_key_builder(COLLAB_FILTER, shape);

        builder.param("pooled", u8::from(shape.pooled)).build()
    }

    fn shape(&self, candidate: FilterCandidate) -> LaunchShape {
        let lanes = GROUP_LANES * candidate.groups();
        LaunchShape { x: lanes, y: 1 }
    }

    fn shared_bytes(&self, candidate: FilterCandidate) -> usize {
        let kind = match candidate.transpose() {
            FilterTranspose::Shuffle => CollabKind::Filter,
            FilterTranspose::Lds => CollabKind::FilterLds,
        };
        let key = CollabEntryKey {
            kind,
            groups: candidate.groups(),
            channels: self.shape.channels,
            search: SearchType::F32,
            tiled: false,
            bucket: None,
        };

        collab_entry_shared_bytes(key)
    }

    fn min_plane_size(&self, _candidate: FilterCandidate) -> u32 {
        GROUP_LANES
    }

    fn entry(&self, candidate: FilterCandidate) -> &'static KernelEntry {
        let found = filter_kernel(candidate.groups(), self.shape.channels, candidate.transpose());
        found.expect("legal collab_filter candidate has an emitted entry")
    }

    fn spec(&self, candidate: FilterCandidate) -> Vec<u32> {
        let entry = self.entry(candidate);
        filter_spec(entry, &self.shape)
    }

    fn launch(&self, candidate: FilterCandidate, outputs: &CollabOutputs) -> Result<(), GpuError> {
        let inputs = &self.inputs;
        let values = &self.values;
        let shape = &self.shape;
        let launch = CollabFilterLaunch {
            ring: &inputs.ring,
            members: &self.members,
            neighbour_slots: &inputs.neighbour_slots,
            noise: &inputs.noise,
            noise_map: inputs.noise_map.as_ref(),
            dct_profile: &inputs.dct_profile,
            kaiser: &inputs.kaiser,
            accum: &outputs.accum,
            wsum: &outputs.wsum,
            group_weight: &outputs.group_weight,
            centre_slot: values.centre_slot,
            lambda_ht: values.lambda_ht,
            accum_scale: values.accum_scale,
            pool_ratio: values.pool_ratio,
            grid_frames: shape.grid_frames,
            width: shape.width,
            height: shape.height,
            channels: shape.channels,
            pooled: shape.pooled,
            write_group_weight: shape.write_group_weight,
        };

        self.client
            .run_collab_filter_with(&launch, candidate.groups(), candidate.transpose())
    }

    fn real_outputs(&self) -> CollabOutputs {
        self.outputs.clone()
    }

    fn scratch_outputs(&self) -> Result<CollabOutputs, GpuError> {
        scratch_collab_outputs(&self.client, &self.outputs)
    }

    fn clear_outputs(&self, outputs: &CollabOutputs) -> Result<(), GpuError> {
        clear_collab_outputs(&self.client, outputs)
    }

    fn read_planes(&self, outputs: &CollabOutputs) -> Result<Vec<Vec<f32>>, GpuError> {
        read_collab_planes(&self.client, outputs)
    }
}
