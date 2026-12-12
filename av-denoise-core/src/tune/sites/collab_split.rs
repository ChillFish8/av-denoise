use std::sync::LazyLock;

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
use crate::collab::SEARCH_GROUPS;
use crate::collab::constants::{Centre, CollabVariant, FilterTranspose, GROUP_LANES, MEMBER_WORDS};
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
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::zero::zero_words;
use crate::tune::family::{Dimension, DimensionFamilies, DimensionValue, Families, FamilyId, FlatFamily};
use crate::tune::fidelity::Fidelity;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::key::SiteKey;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::site::VariantSite;
use crate::tune::site::{LaunchShape, SiteCandidate};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::{DeviceLimits, Legality};

/// The collab search kernel.
pub const COLLAB_SEARCH: &str = "collab_search";
/// The collab filter kernel.
pub const COLLAB_FILTER: &str = "collab_filter";

/// Centre sources the split search kernel builds, the global baseline first.
const SEARCH_CENTRE_OPTIONS: [Centre; 4] = [
    Centre::Global,
    Centre::Tiled,
    Centre::Sliding,
    Centre::StripShared,
];

/// Whether a centre and batched combination is built by the split search kernel.
const fn builds_search(centre: Centre, batched: bool) -> bool {
    let unbatched_only = matches!(centre, Centre::Sliding | Centre::StripShared);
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
        Fidelity::Exact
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
        if candidate.0.centre == Centre::StripShared {
            return CollabEntryKey {
                kind: CollabKind::SearchStrip,
                groups: SEARCH_GROUPS,
                channels: self.shape.channels,
                search: self.search_type(),
                tiled: false,
                bucket: None,
            };
        }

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
        let lanes = candidate.0.lanes();
        LaunchShape { x: lanes, y: 1 }
    }

    fn shared_bytes(&self, candidate: SearchVariant) -> usize {
        let key = self.entry_key(candidate);
        collab_entry_shared_bytes(key)
    }

    fn min_plane_size(&self, _candidate: SearchVariant) -> u32 {
        GROUP_LANES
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
            colour_gains: inputs.colour_gains.as_ref(),
            colour_means: inputs.colour_means.as_ref(),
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
            colour_scale: values.colour_scale,
            colour_on: values.colour_on,
            grid_frames: shape.grid_frames,
            width: shape.width,
            height: shape.height,
            channels: shape.channels,
            pooled: shape.pooled,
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
