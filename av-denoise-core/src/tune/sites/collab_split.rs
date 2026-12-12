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
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::CollabClientExt;
use crate::collab::SEARCH_GROUPS;
use crate::collab::constants::{Centre, CollabVariant, FilterTranspose, GROUP_LANES, MEMBER_WORDS};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::constants::{GROUP_SIZE_MASK, GROUP_USES_GRID, unpack_pos_host, unpack_t_host};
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
use crate::collab::geometry::{ref_pos, refs_along};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::search::{CollabSearchLaunch, search_kernel, search_spec};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::{MAX_K, PATCH_SIZE};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::zero::zero_words;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::noise::GRAIN_LAGS;
use crate::tune::family::{Dimension, DimensionFamilies, DimensionValue, Families, FamilyId, FlatFamily};
use crate::tune::fidelity::Fidelity;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::fidelity::{CompareResult, FidelityClass};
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
const SEARCH_CENTRE_OPTIONS: [Centre; 5] = [
    Centre::Global,
    Centre::Tiled,
    Centre::Sliding,
    Centre::StripShared,
    Centre::SlidingBox,
];

/// Whether a centre and batched combination is built by the split search kernel.
const fn builds_search(centre: Centre, batched: bool) -> bool {
    let unbatched_only = matches!(centre, Centre::Sliding | Centre::StripShared | Centre::SlidingBox);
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
        if self.0.centre == Centre::SlidingBox {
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
        let lanes = candidate.0.lanes();
        LaunchShape { x: lanes, y: 1 }
    }

    fn shared_bytes(&self, candidate: SearchVariant) -> usize {
        let key = self.entry_key(candidate);
        collab_entry_shared_bytes(key)
    }

    fn min_plane_size(&self, candidate: SearchVariant) -> u32 {
        if candidate.0.centre == Centre::SlidingBox {
            1
        } else {
            GROUP_LANES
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
            tie_margin: SEARCH_TIE_MARGIN,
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

/// Float tie margin allowed when verifying reassociated search member picks.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) const SEARCH_TIE_MARGIN: f32 = 1e-5;

/// Inputs needed to verify decoded `collab_search` member picks on the host.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct SearchVerifyContext<'a> {
    /// Interleaved f32 frame ring.
    pub(crate) ring: &'a [f32],
    /// Ring slot index of each temporal neighbour.
    pub(crate) neighbour_slots: &'a [u32],
    /// Optional grain autocovariance table when grain matching is active.
    pub(crate) grain_autocov: Option<&'a [f32]>,
    /// Ring slot holding the centre frame.
    pub(crate) centre_slot: u32,
    /// Frame width in pixels.
    pub(crate) width: u32,
    /// Frame height in pixels.
    pub(crate) height: u32,
    /// Channels per pixel, 1 for luma and 2 for chroma.
    pub(crate) channels: u32,
    /// Temporal radius in frames.
    pub(crate) radius: u32,
    /// Frames per temporal volume, 2 or 4.
    pub(crate) grid_frames: u32,
    /// Whether the search scored candidates in f16 precision.
    pub(crate) f16_search: bool,
    /// Allowed distance margin above the baseline's worst picked member.
    pub(crate) tie_margin: f32,
}

/// Computes the host patch distance between `patch_a` (`(x, y, slot)`) and `patch_b`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn host_patch_distance(
    context: &SearchVerifyContext,
    patch_a: (u32, u32, u32),
    patch_b: (u32, u32, u32),
    apply_grain: bool,
) -> f64 {
    let (ax, ay, a_slot) = patch_a;
    let (bx, by, b_slot) = patch_b;
    let width = context.width as usize;
    let height = context.height as usize;
    let channels = context.channels as usize;
    let a_base = a_slot as usize * height;
    let b_base = b_slot as usize * height;
    let mut sum = 0.0_f64;

    for row in 0..PATCH_SIZE as usize {
        let a_row = (a_base + ay as usize + row) * width + ax as usize;
        let b_row = (b_base + by as usize + row) * width + bx as usize;

        for col in 0..PATCH_SIZE as usize {
            let a_pixel = (a_row + col) * channels;
            let b_pixel = (b_row + col) * channels;

            for ch in 0..channels {
                let a_raw = context.ring[a_pixel + ch];
                let b_raw = context.ring[b_pixel + ch];
                let (a_val, b_val) = if context.f16_search {
                    let a_half = half::f16::from_f32(a_raw).to_f32();
                    let b_half = half::f16::from_f32(b_raw).to_f32();
                    (f64::from(a_half), f64::from(b_half))
                } else {
                    (f64::from(a_raw), f64::from(b_raw))
                };
                let diff = a_val - b_val;
                sum += diff * diff;
            }
        }
    }

    let scale = if context.channels == 1 { 3.0_f64 } else { 1.5_f64 };
    let scored = sum * scale;

    if !apply_grain {
        return scored;
    }

    let Some(autocov) = context.grain_autocov else {
        return scored;
    };

    let unit = 128.0_f64 * scale;
    let zero_share = unit * f64::from(autocov[0]);
    let dx = (bx as i32 - ax as i32).unsigned_abs();
    let dy = (by as i32 - ay as i32).unsigned_abs();
    let lagged = if dx < GRAIN_LAGS && dy < GRAIN_LAGS {
        f64::from(autocov[(dy * GRAIN_LAGS + dx) as usize])
    } else {
        0.0_f64
    };

    scored - zero_share + unit * lagged
}

/// Verifies decoded `collab_search` member words against the baseline with a tie-bound SSD check.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn verify_search_members(
    baseline: &[u32],
    candidate: &[u32],
    context: &SearchVerifyContext,
) -> CompareResult {
    let refs_x = refs_along(context.width);
    let refs_y = refs_along(context.height);
    let refs = (refs_x * refs_y) as usize;
    let expected_words = refs * MEMBER_WORDS as usize;

    if baseline.len() != expected_words || candidate.len() != expected_words {
        let reason = format!(
            "member buffer length mismatch: expected {expected_words}, baseline {}, candidate {}",
            baseline.len(),
            candidate.len()
        );
        return CompareResult::Fail(reason);
    }

    let max_x = context.width - PATCH_SIZE;
    let max_y = context.height - PATCH_SIZE;
    let max_t = 2 * context.radius;
    let margin = f64::from(context.tie_margin);

    for ref_idx in 0..refs {
        let off = ref_idx * MEMBER_WORDS as usize;
        let base = &baseline[off..off + MEMBER_WORDS as usize];
        let cand = &candidate[off..off + MEMBER_WORDS as usize];

        let rx = ref_pos(ref_idx as u32 % refs_x, context.width);
        let ry = ref_pos(ref_idx as u32 / refs_x, context.height);

        let cand_word = cand[MAX_K as usize];
        let cand_k = cand_word & GROUP_SIZE_MASK;
        let cand_grid = (cand_word & GROUP_USES_GRID) != 0;

        if cand_k == 0 || cand_k > MAX_K || !cand_k.is_power_of_two() {
            let reason = format!("ref {ref_idx} has invalid member count {cand_k}");
            return CompareResult::Fail(reason);
        }

        let first_pos = unpack_pos_host(cand[0]);
        let first_t = unpack_t_host(cand[0]);
        if first_pos != (rx, ry) || first_t != 0 {
            let reason = format!(
                "ref {ref_idx} member[0] is ({first_pos:?}, t={first_t}), expected (({rx}, {ry}), t=0)"
            );
            return CompareResult::Fail(reason);
        }

        let cand_len = cand_k as usize;
        for m in 0..cand_len {
            let packed = cand[m];
            let (mx, my) = unpack_pos_host(packed);
            let mt = unpack_t_host(packed);
            if mx > max_x || my > max_y || mt > max_t {
                let reason = format!(
                    "ref {ref_idx} member[{m}] out of bounds: ({mx}, {my}, t={mt}) for max ({max_x}, {max_y}, t={max_t})"
                );
                return CompareResult::Fail(reason);
            }

            if cand[..m].contains(&packed) {
                let reason = format!("ref {ref_idx} has duplicate member[{m}] = {packed:#x}");
                return CompareResult::Fail(reason);
            }
        }

        if cand == base {
            continue;
        }

        let base_word = base[MAX_K as usize];
        let base_k = base_word & GROUP_SIZE_MASK;
        let base_grid = (base_word & GROUP_USES_GRID) != 0;
        let base_len = base_k as usize;

        if !base_grid && !cand_grid {
            if cand_k != base_k {
                let reason =
                    format!("ref {ref_idx} member count mismatch: baseline {base_k}, candidate {cand_k}");
                return CompareResult::Fail(reason);
            }

            let mut base_worst = f64::NEG_INFINITY;
            for &packed in &base[1..base_len] {
                let (bx, by) = unpack_pos_host(packed);
                let dist = host_patch_distance(
                    context,
                    (rx, ry, context.centre_slot),
                    (bx, by, context.centre_slot),
                    true,
                );
                base_worst = base_worst.max(dist);
            }

            for (m, &packed) in cand[1..cand_len].iter().enumerate() {
                if base[..base_len].contains(&packed) {
                    continue;
                }

                let (cx, cy) = unpack_pos_host(packed);
                let dist = host_patch_distance(
                    context,
                    (rx, ry, context.centre_slot),
                    (cx, cy, context.centre_slot),
                    true,
                );
                if dist > base_worst + margin {
                    let excess = dist - base_worst;
                    let reason = format!(
                        "ref {ref_idx} member[{}] ({cx}, {cy}) worse than 8th best by {excess:.3e} (dist={dist:.6}, base_worst={base_worst:.6})",
                        m + 1
                    );
                    return CompareResult::Fail(reason);
                }
            }
        } else if base_grid && cand_grid {
            let grid_frames = context.grid_frames as usize;
            let volumes = MAX_K as usize / grid_frames;
            let mut base_anchor_worst = f64::NEG_INFINITY;

            for volume in 1..volumes {
                let packed = base[volume * grid_frames];
                let (bx, by) = unpack_pos_host(packed);
                let dist = host_patch_distance(
                    context,
                    (rx, ry, context.centre_slot),
                    (bx, by, context.centre_slot),
                    true,
                );
                base_anchor_worst = base_anchor_worst.max(dist);
            }

            for volume in 0..volumes {
                let first = volume * grid_frames;
                let cand_anchor = cand[first];
                let (ax, ay) = unpack_pos_host(cand_anchor);
                let anchor_t = unpack_t_host(cand_anchor);
                if anchor_t != 0 {
                    let reason = format!("ref {ref_idx} volume {volume} anchor has t={anchor_t}");
                    return CompareResult::Fail(reason);
                }

                if volume > 0 && cand_anchor != base[first] {
                    let dist = host_patch_distance(
                        context,
                        (rx, ry, context.centre_slot),
                        (ax, ay, context.centre_slot),
                        true,
                    );
                    if dist > base_anchor_worst + margin {
                        let excess = dist - base_anchor_worst;
                        let reason = format!(
                            "ref {ref_idx} volume {volume} anchor ({ax}, {ay}) worse than baseline anchors by {excess:.3e}"
                        );
                        return CompareResult::Fail(reason);
                    }
                }

                if cand_anchor == base[first] {
                    let mut base_temp_worst = f64::NEG_INFINITY;
                    for j in 1..grid_frames {
                        let packed = base[first + j];
                        let (bx, by) = unpack_pos_host(packed);
                        let bt = unpack_t_host(packed);
                        let slot = context.neighbour_slots[(bt - 1) as usize];
                        let dist = host_patch_distance(
                            context,
                            (ax, ay, context.centre_slot),
                            (bx, by, slot),
                            false,
                        );
                        base_temp_worst = base_temp_worst.max(dist);
                    }

                    for j in 1..grid_frames {
                        let packed = cand[first + j];
                        let ct = unpack_t_host(packed);
                        if ct == 0 {
                            let reason = format!("ref {ref_idx} volume {volume} temporal slot {j} has t=0");
                            return CompareResult::Fail(reason);
                        }

                        if base[first + 1..first + grid_frames].contains(&packed) {
                            continue;
                        }

                        let (cx, cy) = unpack_pos_host(packed);
                        let slot = context.neighbour_slots[(ct - 1) as usize];
                        let dist = host_patch_distance(
                            context,
                            (ax, ay, context.centre_slot),
                            (cx, cy, slot),
                            false,
                        );
                        if dist > base_temp_worst + margin {
                            let excess = dist - base_temp_worst;
                            let reason = format!(
                                "ref {ref_idx} volume {volume} temporal member ({cx}, {cy}, t={ct}) worse than baseline by {excess:.3e}"
                            );
                            return CompareResult::Fail(reason);
                        }
                    }
                } else {
                    for j in 1..grid_frames {
                        let ct = unpack_t_host(cand[first + j]);
                        if ct == 0 {
                            let reason = format!("ref {ref_idx} volume {volume} temporal slot {j} has t=0");
                            return CompareResult::Fail(reason);
                        }
                    }
                }
            }
        } else {
            let mut base_centre_worst = f64::NEG_INFINITY;
            for &packed in &base[1..base_len] {
                if unpack_t_host(packed) == 0 {
                    let (bx, by) = unpack_pos_host(packed);
                    let dist = host_patch_distance(
                        context,
                        (rx, ry, context.centre_slot),
                        (bx, by, context.centre_slot),
                        true,
                    );
                    base_centre_worst = base_centre_worst.max(dist);
                }
            }

            if base_centre_worst.is_finite() {
                for &packed in &cand[1..cand_len] {
                    if unpack_t_host(packed) == 0 && !base[..base_len].contains(&packed) {
                        let (cx, cy) = unpack_pos_host(packed);
                        let dist = host_patch_distance(
                            context,
                            (rx, ry, context.centre_slot),
                            (cx, cy, context.centre_slot),
                            true,
                        );
                        if dist > base_centre_worst + margin {
                            let excess = dist - base_centre_worst;
                            let reason = format!(
                                "ref {ref_idx} mixed grid/centre pick ({cx}, {cy}) worse than baseline by {excess:.3e}"
                            );
                            return CompareResult::Fail(reason);
                        }
                    }
                }
            }
        }
    }

    CompareResult::Pass
}
