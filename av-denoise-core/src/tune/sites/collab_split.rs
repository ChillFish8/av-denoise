use std::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::collab::{
    BATCHED_DIMENSION,
    CENTRE_DIMENSION,
    CollabInputs,
    CollabOutputs,
    CollabShape,
    CollabValues,
    VARIANT_COUNT,
    VARIANTS,
    WALK_DIMENSION,
    blank_collab_inputs,
    blank_collab_outputs,
    clear_collab_outputs,
    collab_compose,
    collab_key_builder,
    collab_value_of,
    compare_collab_outputs,
    scratch_collab_outputs,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::collab::{
    GpuCollabInputs,
    GpuCollabOutputs,
    clear_gpu_collab_outputs,
    read_gpu_collab_planes,
    scratch_gpu_collab_outputs,
};
use super::no_cubes;
use crate::collab::geometry::fused_cubes_x;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::gpu::filter::{CollabFilterLaunch, filter_kernel, filter_spec};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::gpu::search::{CollabSearchLaunch, search_kernel, search_spec};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::gpu::{
    CollabEntryKey,
    CollabKind,
    RadiusBucket,
    SearchType,
    collab_entry_name,
    collab_entry_shared_bytes,
};
use crate::collab::kernels::fused::{
    Centre,
    CollabVariant,
    GROUP_LANES,
    MEMBER_WORDS,
    TRANSPOSE_REGION_FLOATS,
    collab_filter,
    collab_search,
};
use crate::collab::{PATCH_SIZE, SEARCH_GROUPS};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::gpu::zero::zero_words as gpu_zero_words;
use crate::noise::{DERIVED_WORDS, GRAIN_AUTOCOV_WORDS};
use crate::tune::family::{Dimension, DimensionFamilies, Families, FamilyId, FlatFamily};
use crate::tune::fidelity::{CompareResult, Fidelity, diff_integers};
use crate::tune::gpu::{bind, read_i32, zero_words, zeroed_words};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::gpu_site::GpuVariantSite;
use crate::tune::key::SiteKey;
use crate::tune::site::{LaunchShape, SiteCandidate, VariantSite};
use crate::tune::{DeviceLimits, Legality};

/// The collab search kernel.
pub const COLLAB_SEARCH: &str = "collab_search";
/// The collab filter kernel.
pub const COLLAB_FILTER: &str = "collab_filter";

/// How many search variants exist, the collab variants with 8 groups per cube.
pub const SEARCH_VARIANT_COUNT: usize = VARIANT_COUNT / 3;

const fn search_variants() -> [SearchVariant; SEARCH_VARIANT_COUNT] {
    let mut variants = [SearchVariant(VARIANTS[0]); SEARCH_VARIANT_COUNT];
    let mut index = 0;

    while index < SEARCH_VARIANT_COUNT {
        variants[index] = SearchVariant(VARIANTS[index]);
        index += 1;
    }

    variants
}

const fn leading_variants_have_search_groups() -> bool {
    let mut index = 0;

    while index < SEARCH_VARIANT_COUNT {
        if VARIANTS[index].groups != SEARCH_GROUPS {
            return false;
        }

        index += 1;
    }

    true
}

// The collab listing varies the group count outermost, so its first third is every 8-group variant.
const _: () = assert!(
    leading_variants_have_search_groups(),
    "the first SEARCH_VARIANT_COUNT collab variants must all run 8 groups per cube"
);

/// Every search variant, baseline first.
pub const SEARCH_VARIANTS: [SearchVariant; SEARCH_VARIANT_COUNT] = search_variants();

/// The collab dimensions the search varies, which leave out the group count.
const SEARCH_DIMENSIONS: &[Dimension] = &[CENTRE_DIMENSION, BATCHED_DIMENSION, WALK_DIMENSION];

/// The collab dimension index of each search dimension.
const COLLAB_DIMENSION_OF: [usize; 3] = [0, 1, 3];

/// The collab group option index the search runs, its baseline's.
const SEARCH_GROUP_INDEX: usize = 0;

fn search_value_of(variant: SearchVariant, dimension: usize) -> usize {
    let collab_dimension = COLLAB_DIMENSION_OF[dimension];
    collab_value_of(variant.0, collab_dimension)
}

/// The search variant with the given centre, batched and walk option indices, or `None` if the kernel
/// does not build it.
fn search_compose(values: &[usize]) -> Option<SearchVariant> {
    let &[centre, batched, walk] = values else {
        panic!("a search variant takes three option indices");
    };

    let collab_values = [centre, batched, SEARCH_GROUP_INDEX, walk];
    let variant = collab_compose(&collab_values)?;

    Some(SearchVariant(variant))
}

/// One way to run the search kernel, a collab variant at 8 groups per cube.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchVariant(pub CollabVariant);

impl SiteCandidate for SearchVariant {
    const SITE: &'static str = COLLAB_SEARCH;
    const ALL: &'static [Self] = &SEARCH_VARIANTS;

    fn name(self) -> &'static str {
        self.0.name()
    }

    fn fidelity(self) -> Fidelity {
        self.0.fidelity()
    }

    fn families() -> Families<Self> {
        Families::Dimensions(DimensionFamilies {
            dimensions: SEARCH_DIMENSIONS,
            value_of: search_value_of,
            compose: search_compose,
        })
    }
}

/// How many reference patches one filter cube handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterCandidate {
    Groups8,
    Groups4,
    Groups16,
}

impl FilterCandidate {
    pub fn groups(self) -> u32 {
        match self {
            FilterCandidate::Groups8 => 8,
            FilterCandidate::Groups4 => 4,
            FilterCandidate::Groups16 => 16,
        }
    }
}

const FILTER_CANDIDATES: [FilterCandidate; 3] = [
    FilterCandidate::Groups8,
    FilterCandidate::Groups4,
    FilterCandidate::Groups16,
];

/// One family per group count.
const FILTER_FAMILIES: &[FlatFamily<FilterCandidate>] = &[
    FlatFamily {
        id: FamilyId("groups8"),
        representative: FilterCandidate::Groups8,
        members: &[FilterCandidate::Groups8],
    },
    FlatFamily {
        id: FamilyId("groups4"),
        representative: FilterCandidate::Groups4,
        members: &[FilterCandidate::Groups4],
    },
    FlatFamily {
        id: FamilyId("groups16"),
        representative: FilterCandidate::Groups16,
        members: &[FilterCandidate::Groups16],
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
        }
    }

    fn fidelity(self) -> Fidelity {
        Fidelity::Exact
    }

    fn families() -> Families<Self> {
        Families::Flat(FILTER_FAMILIES)
    }
}

/// The member buffer the search writes and the filter reads.
#[derive(Debug, Clone)]
pub struct SearchOutputs {
    pub members: Handle,
    /// Reference patches, [MEMBER_WORDS](crate::collab::kernels::fused::MEMBER_WORDS) words
    /// each.
    pub refs: usize,
}

impl SearchOutputs {
    /// A member buffer for `refs` references, zeroed on the GPU.
    pub fn zeroed(client: &Client, refs: usize) -> SearchOutputs {
        let words = refs * MEMBER_WORDS as usize;
        let members = client.empty(words * size_of::<u32>());
        zero_words(client, &members, words);

        SearchOutputs { members, refs }
    }

    pub fn words(&self) -> usize {
        self.refs * MEMBER_WORDS as usize
    }
}

/// One `collab_search` pass, with its candidate distances read as `S`.
#[derive(Clone)]
pub struct CollabSearchSite<S: Float> {
    pub client: Client,
    pub inputs: CollabInputs,
    pub values: CollabValues,
    pub shape: CollabShape,
    pub outputs: SearchOutputs,
    pub search: PhantomData<S>,
}

impl<S: Float> VariantSite for CollabSearchSite<S> {
    type Candidate = SearchVariant;
    type Outputs = SearchOutputs;

    const PRESCREEN: bool = true;
    const COPIES: bool = true;

    fn client(&self) -> &Client {
        &self.client
    }

    fn key(&self) -> SiteKey {
        let shape = &self.shape;
        let builder = collab_key_builder(COLLAB_SEARCH, shape)
            .param("f16", u8::from(shape.f16_search))
            .param("grain", u8::from(shape.grain_matching));

        builder.build()
    }

    /// The exact compile-time shape and the search type, which the bucketed key leaves out.
    ///
    /// Pooling is left out because the search never reads it.
    fn compile_identity(&self) -> String {
        let search = std::any::type_name::<S>();
        let shape = CollabShape {
            pooled: false,
            ..self.shape
        };

        format!("{shape:?}|{search}")
    }

    fn shape(&self, candidate: SearchVariant) -> LaunchShape {
        let lanes = candidate.0.lanes();
        LaunchShape { x: lanes, y: 1 }
    }

    /// The centre tile, the only shared buffer the search allocates.
    fn shared_bytes(&self, candidate: SearchVariant) -> usize {
        let shape = &self.shape;
        let tile_elements = candidate.0.tile_elements(shape.spatial_radius, shape.channels);
        tile_elements as usize * size_of::<S>()
    }

    fn min_plane_size(&self, _candidate: SearchVariant) -> u32 {
        GROUP_LANES
    }

    fn output_handles(&self, outputs: &SearchOutputs) -> Vec<Handle> {
        vec![outputs.members.clone()]
    }

    fn launch(&self, candidate: SearchVariant, outputs: &SearchOutputs) {
        let cubes_x = fused_cubes_x(self.shape.width, SEARCH_GROUPS);
        let cube_count = CubeCount::new_2d(cubes_x, self.shape.refs_y);

        self.dispatch(candidate, outputs, cube_count);
    }

    /// A launch with no cubes, which compiles the kernel without running it.
    fn compile_only(&self, candidate: SearchVariant, outputs: &SearchOutputs) {
        let no_cubes = no_cubes(&self.client);
        self.dispatch(candidate, outputs, no_cubes);
    }

    fn real_outputs(&self) -> SearchOutputs {
        self.outputs.clone()
    }

    fn scratch_outputs(&self) -> SearchOutputs {
        SearchOutputs::zeroed(&self.client, self.outputs.refs)
    }

    /// Zeroes as many words as a launch binds, so a compile-only copy's one word is cleared too.
    fn clear_outputs(&self, outputs: &SearchOutputs) {
        let words = outputs.words().max(1);
        zero_words(&self.client, &outputs.members, words);
    }

    /// The copy's frame-sized buffers hold one word each, which [VariantSite::compile_only] never
    /// reads.
    fn on_client(&self, client: &Client) -> Option<Self> {
        let inputs = blank_collab_inputs(client);
        let members = zeroed_words(client, 1);
        let outputs = SearchOutputs { members, refs: 0 };

        Some(Self {
            client: client.clone(),
            inputs,
            outputs,
            ..self.clone()
        })
    }

    /// The members must match word for word.
    fn compare(
        &self,
        baseline: &SearchOutputs,
        candidate: &SearchOutputs,
        fidelity: Fidelity,
    ) -> Result<CompareResult, anyhow::Error> {
        let expected = read_i32(&self.client, &baseline.members, baseline.words())?;
        let actual = read_i32(&self.client, &candidate.members, candidate.words())?;
        let diff = diff_integers(&expected, &actual);
        let verdict = fidelity.judge(&[diff]);

        Ok(verdict)
    }

    fn baseline(&self) -> SearchVariant {
        let variant = CollabVariant::baseline_for(self.shape.uniform_walk_only);
        SearchVariant(variant)
    }

    fn legal(&self, candidate: SearchVariant, _limits: &DeviceLimits, legality: &Legality) -> bool {
        let uniform_only = self.shape.uniform_walk_only || legality.uniform_walk_only;
        candidate.0.runs_where(uniform_only)
    }
}

impl<S: Float> CollabSearchSite<S> {
    /// Launches `candidate` over `cube_count` cubes.
    fn dispatch(&self, candidate: SearchVariant, outputs: &SearchOutputs, cube_count: CubeCount) {
        let lanes = candidate.0.lanes();
        let inputs = &self.inputs;
        let values = &self.values;
        let shape = &self.shape;
        let cube_dim = CubeDim::new_1d(lanes);
        let words = outputs.words().max(1);

        let ring = bind(&inputs.ring, inputs.ring_len);
        let search_ring = bind(&inputs.search_ring, inputs.search_len);
        let mv_field = bind(&inputs.mv_field, inputs.mv_len);
        let confidence = bind(&inputs.confidence, inputs.conf_len);
        let neighbour_slots = bind(&inputs.neighbour_slots, inputs.neighbour_slots_len);
        let grain_autocov = bind(&inputs.grain_autocov, GRAIN_AUTOCOV_WORDS as usize);
        let members = bind(&outputs.members, words);

        unsafe {
            collab_search::launch_unchecked::<S>(
                &self.client,
                cube_count,
                cube_dim,
                shape.channels as usize,
                ring,
                search_ring,
                mv_field,
                confidence,
                neighbour_slots,
                grain_autocov,
                members,
                values.centre_slot,
                values.c_min,
                shape.f16_search,
                shape.radius,
                shape.grid_frames,
                shape.mv_stride,
                shape.conf_stride,
                shape.blk_step,
                shape.blksize,
                shape.blocks_x,
                shape.blocks_y,
                shape.width,
                shape.height,
                shape.channels,
                shape.spatial_radius,
                shape.refs_x,
                shape.grain_matching,
                candidate.0,
            );
        }
    }
}

/// One `collab_filter` pass over the groups a `collab_search` pass wrote to `members`.
#[derive(Clone)]
pub struct CollabFilterSite {
    pub client: Client,
    pub inputs: CollabInputs,
    /// [MEMBER_WORDS](crate::collab::kernels::fused::MEMBER_WORDS) words per reference.
    pub members: Handle,
    pub values: CollabValues,
    pub shape: CollabShape,
    pub outputs: CollabOutputs,
}

impl VariantSite for CollabFilterSite {
    type Candidate = FilterCandidate;
    type Outputs = CollabOutputs;

    const COPIES: bool = true;

    fn client(&self) -> &Client {
        &self.client
    }

    fn key(&self) -> SiteKey {
        let shape = &self.shape;
        let builder = collab_key_builder(COLLAB_FILTER, shape);

        builder.param("pooled", u8::from(shape.pooled)).build()
    }

    /// The exact compile-time shape, which the bucketed key leaves out.
    ///
    /// Grain matching is left out because the filter never reads it.
    fn compile_identity(&self) -> String {
        let shape = CollabShape {
            grain_matching: false,
            ..self.shape
        };

        format!("{shape:?}")
    }

    fn shape(&self, candidate: FilterCandidate) -> LaunchShape {
        let lanes = GROUP_LANES * candidate.groups();
        LaunchShape { x: lanes, y: 1 }
    }

    /// The transpose regions, one per group.
    fn shared_bytes(&self, candidate: FilterCandidate) -> usize {
        let transpose_floats = candidate.groups() * TRANSPOSE_REGION_FLOATS;
        transpose_floats as usize * size_of::<f32>()
    }

    fn min_plane_size(&self, _candidate: FilterCandidate) -> u32 {
        GROUP_LANES
    }

    fn output_handles(&self, outputs: &CollabOutputs) -> Vec<Handle> {
        outputs.handles()
    }

    fn launch(&self, candidate: FilterCandidate, outputs: &CollabOutputs) {
        let cubes_x = fused_cubes_x(self.shape.width, candidate.groups());
        let cube_count = CubeCount::new_2d(cubes_x, self.shape.refs_y);

        self.dispatch(candidate, outputs, cube_count);
    }

    /// A launch with no cubes, which compiles the kernel without running it.
    fn compile_only(&self, candidate: FilterCandidate, outputs: &CollabOutputs) {
        let no_cubes = no_cubes(&self.client);
        self.dispatch(candidate, outputs, no_cubes);
    }

    fn real_outputs(&self) -> CollabOutputs {
        self.outputs.clone()
    }

    fn scratch_outputs(&self) -> CollabOutputs {
        scratch_collab_outputs(&self.client, &self.outputs)
    }

    fn clear_outputs(&self, outputs: &CollabOutputs) {
        clear_collab_outputs(&self.client, outputs);
    }

    /// The copy's frame-sized buffers hold one word each, which [VariantSite::compile_only] never
    /// reads. The small fixed-size tables keep their sizes.
    fn on_client(&self, client: &Client) -> Option<Self> {
        let inputs = blank_collab_inputs(client);
        let members = zeroed_words(client, MEMBER_WORDS as usize);
        let outputs = blank_collab_outputs(client);

        Some(Self {
            client: client.clone(),
            inputs,
            members,
            outputs,
            ..self.clone()
        })
    }

    fn compare(
        &self,
        baseline: &CollabOutputs,
        candidate: &CollabOutputs,
        fidelity: Fidelity,
    ) -> Result<CompareResult, anyhow::Error> {
        compare_collab_outputs(&self.client, baseline, candidate, fidelity)
    }
}

impl CollabFilterSite {
    /// Launches `candidate` over `cube_count` cubes.
    fn dispatch(&self, candidate: FilterCandidate, outputs: &CollabOutputs, cube_count: CubeCount) {
        let groups = candidate.groups();
        let lanes = GROUP_LANES * groups;
        let inputs = &self.inputs;
        let values = &self.values;
        let shape = &self.shape;
        let cube_dim = CubeDim::new_1d(lanes);
        let member_words = (outputs.refs * MEMBER_WORDS as usize).max(1);

        let ring = bind(&inputs.ring, inputs.ring_len);
        let ring_scalar = bind(&inputs.ring, inputs.ring_len);
        let members = bind(&self.members, member_words);
        let neighbour_slots = bind(&inputs.neighbour_slots, inputs.neighbour_slots_len);
        let noise = bind(&inputs.noise, DERIVED_WORDS as usize);
        let colour_gains = bind(&inputs.colour_gains, inputs.colour_gains_len);
        let colour_means = bind(&inputs.colour_means, inputs.colour_means_len);
        let noise_map = bind(&inputs.noise_map, inputs.noise_map_len);
        let dct_profile = bind(&inputs.dct_profile, 8);
        let kaiser = bind(&inputs.kaiser, PATCH_SIZE as usize);
        let accum = bind(&outputs.accum, outputs.accum_len);
        let wsum = bind(&outputs.wsum, outputs.wsum_len);
        let group_weight = bind(&outputs.group_weight, outputs.refs);
        let colour_on = u32::from(values.colour_on);

        unsafe {
            collab_filter::launch_unchecked(
                &self.client,
                cube_count,
                cube_dim,
                shape.channels as usize,
                ring,
                ring_scalar,
                members,
                neighbour_slots,
                noise,
                colour_gains,
                colour_means,
                noise_map,
                dct_profile,
                kaiser,
                accum,
                wsum,
                group_weight,
                values.centre_slot,
                values.lambda_ht,
                values.accum_scale,
                values.pool_ratio,
                values.colour_scale,
                colour_on,
                shape.grid_frames,
                shape.width,
                shape.height,
                shape.channels,
                shape.refs_x,
                shape.pooled,
                groups,
            );
        }
    }
}

/// The member buffer a rust-gpu search writes and a filter reads.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone)]
pub struct GpuSearchOutputs {
    /// Member buffer holding [MEMBER_WORDS] words per reference patch.
    pub members: GpuBuffer,
    /// Reference patches, [MEMBER_WORDS] words each.
    pub refs: usize,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl GpuSearchOutputs {
    /// Allocates a member buffer for `refs` references, zeroed on the GPU.
    pub fn zeroed(client: &GpuClient, refs: usize) -> Result<Self, GpuError> {
        let words = (refs * MEMBER_WORDS as usize).max(1);
        let bytes = words as u64 * WORD_BYTES;
        let members = client.alloc(bytes)?;
        let whole = members.whole();
        gpu_zero_words(client, whole)?;

        Ok(Self { members, refs })
    }
}

/// One `collab_search` pass on [GpuClient](crate::gpu::GpuClient).
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone)]
pub struct GpuCollabSearchSite {
    /// The rust-gpu client the site launches on.
    pub client: GpuClient,
    /// Input buffers for the pass.
    pub inputs: GpuCollabInputs,
    /// Runtime scalar parameters for the pass.
    pub values: CollabValues,
    /// Compile-time geometry and switches for the pass.
    pub shape: CollabShape,
    /// Output member buffer.
    pub outputs: GpuSearchOutputs,
    /// Radius bucket covering `shape.spatial_radius`.
    bucket: RadiusBucket,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl GpuCollabSearchSite {
    /// Validates `shape.spatial_radius` against the radius buckets and builds a
    /// [GpuCollabSearchSite].
    pub fn new(
        client: GpuClient,
        inputs: GpuCollabInputs,
        values: CollabValues,
        shape: CollabShape,
        outputs: GpuSearchOutputs,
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
impl GpuVariantSite for GpuCollabSearchSite {
    type Candidate = SearchVariant;
    type Outputs = GpuSearchOutputs;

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

    fn launch(&self, candidate: SearchVariant, outputs: &GpuSearchOutputs) -> Result<(), GpuError> {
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

    fn real_outputs(&self) -> GpuSearchOutputs {
        self.outputs.clone()
    }

    fn scratch_outputs(&self) -> Result<GpuSearchOutputs, GpuError> {
        GpuSearchOutputs::zeroed(&self.client, self.outputs.refs)
    }

    fn clear_outputs(&self, outputs: &GpuSearchOutputs) -> Result<(), GpuError> {
        let whole = outputs.members.whole();
        gpu_zero_words(&self.client, whole)
    }

    fn read_planes(&self, outputs: &GpuSearchOutputs) -> Result<Vec<Vec<f32>>, GpuError> {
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
pub struct GpuCollabFilterSite {
    /// The rust-gpu client the site launches on.
    pub client: GpuClient,
    /// Input buffers for the pass.
    pub inputs: GpuCollabInputs,
    /// Member buffer written by the search, [MEMBER_WORDS] words per reference.
    pub members: GpuBuffer,
    /// Runtime scalar parameters for the pass.
    pub values: CollabValues,
    /// Compile-time geometry and switches for the pass.
    pub shape: CollabShape,
    /// Output accumulator and group-weight buffers.
    pub outputs: GpuCollabOutputs,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl GpuVariantSite for GpuCollabFilterSite {
    type Candidate = FilterCandidate;
    type Outputs = GpuCollabOutputs;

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
        let key = CollabEntryKey {
            kind: CollabKind::Filter,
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
        let found = filter_kernel(candidate.groups(), self.shape.channels);
        found.expect("legal collab_filter candidate has an emitted entry")
    }

    fn spec(&self, candidate: FilterCandidate) -> Vec<u32> {
        let entry = self.entry(candidate);
        filter_spec(entry, &self.shape)
    }

    fn launch(&self, candidate: FilterCandidate, outputs: &GpuCollabOutputs) -> Result<(), GpuError> {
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

        self.client.run_collab_filter(&launch, candidate.groups())
    }

    fn real_outputs(&self) -> GpuCollabOutputs {
        self.outputs.clone()
    }

    fn scratch_outputs(&self) -> Result<GpuCollabOutputs, GpuError> {
        scratch_gpu_collab_outputs(&self.client, &self.outputs)
    }

    fn clear_outputs(&self, outputs: &GpuCollabOutputs) -> Result<(), GpuError> {
        clear_gpu_collab_outputs(&self.client, outputs)
    }

    fn read_planes(&self, outputs: &GpuCollabOutputs) -> Result<Vec<Vec<f32>>, GpuError> {
        read_gpu_collab_planes(&self.client, outputs)
    }
}
