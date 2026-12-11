use std::marker::PhantomData;
use std::sync::LazyLock;

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{COLLAB_FUSED, no_cubes};
use crate::collab::PATCH_SIZE;
use crate::collab::geometry::{BASELINE_GROUPS, fused_cubes_x};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::gpu::fused::{CollabFusedLaunch, fused_kernel, fused_spec};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::collab::gpu::{
    CollabEntryKey,
    CollabKind,
    RadiusBucket,
    SearchType,
    collab_entry_name,
    collab_entry_shared_bytes,
};
use crate::collab::kernels::fused::{Centre, CollabVariant, GROUP_LANES, Walk, collab_fused};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, WORD_BYTES};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::nlmeans::gpu::zero::zero_words as gpu_zero_words;
use crate::noise::{DERIVED_WORDS, GRAIN_AUTOCOV_WORDS};
use crate::tune::family::{Dimension, DimensionFamilies, DimensionValue, Families, FamilyId};
use crate::tune::fidelity::{CompareResult, Fidelity, diff_integers, diff_plane};
use crate::tune::gpu::{bind, read_f32, read_i32, zero_words, zeroed_words};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::tune::gpu_site::GpuVariantSite;
use crate::tune::key::{SiteKey, SiteKeyBuilder};
use crate::tune::site::{LaunchShape, SiteCandidate, VariantSite};
use crate::tune::{DeviceLimits, Legality};

/// Group counts per cube, the baseline's first.
const GROUP_OPTIONS: [u32; 3] = [BASELINE_GROUPS, 4, 16];

/// Walks, the clipped baseline first.
const WALK_OPTIONS: [Walk; 2] = [Walk::Clipped, Walk::Uniform];

/// Centre sources, the global baseline first.
const CENTRE_OPTIONS: [Centre; 3] = [Centre::Global, Centre::Tiled, Centre::Sliding];

/// Batched centre sums off, the baseline, then on.
const BATCHED_OPTIONS: [bool; 2] = [false, true];

/// Whether a combination of dimensions is a variant the kernel builds.
///
/// The batched exchange scores eight candidates of one row at once, so it pairs only with the
/// row-major centres.
const fn builds(centre: Centre, batched: bool) -> bool {
    let sliding = matches!(centre, Centre::Sliding);
    !(sliding && batched)
}

const fn count_variants() -> usize {
    let mut count = 0;
    let mut centre_index = 0;

    while centre_index < CENTRE_OPTIONS.as_slice().len() {
        let mut batched_index = 0;

        while batched_index < BATCHED_OPTIONS.as_slice().len() {
            let centre = CENTRE_OPTIONS[centre_index];
            let batched = BATCHED_OPTIONS[batched_index];
            if builds(centre, batched) {
                count += 1;
            }

            batched_index += 1;
        }

        centre_index += 1;
    }

    count * GROUP_OPTIONS.as_slice().len() * WALK_OPTIONS.as_slice().len()
}

pub(crate) const VARIANT_COUNT: usize = count_variants();

/// Every listed variant the kernel builds, the default baseline first, with the batched option varying
/// fastest.
pub(crate) const VARIANTS: [CollabVariant; VARIANT_COUNT] = listed_variants();

// Keeps the default baseline first.
const _: () = assert!(
    VARIANTS[0].groups == CollabVariant::BASELINE.groups
        && VARIANTS[0].walk as u8 == CollabVariant::BASELINE.walk as u8
        && VARIANTS[0].centre as u8 == CollabVariant::BASELINE.centre as u8
        && VARIANTS[0].batched == CollabVariant::BASELINE.batched,
    "the first listed collab variant must be CollabVariant::BASELINE"
);

/// One centre source family per entry of [CENTRE_OPTIONS].
pub(super) const CENTRE_DIMENSION: Dimension = Dimension {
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
    ],
};

/// One batched centre sums family per entry of [BATCHED_OPTIONS].
pub(super) const BATCHED_DIMENSION: Dimension = Dimension {
    name: "batched",
    values: &[
        DimensionValue {
            id: FamilyId("batched_off"),
        },
        DimensionValue {
            id: FamilyId("batched_on"),
        },
    ],
};

/// One group count family per entry of [GROUP_OPTIONS].
const GROUPS_DIMENSION: Dimension = Dimension {
    name: "groups",
    values: &[
        DimensionValue {
            id: FamilyId("groups8"),
        },
        DimensionValue {
            id: FamilyId("groups4"),
        },
        DimensionValue {
            id: FamilyId("groups16"),
        },
    ],
};

/// One walk family per entry of [WALK_OPTIONS].
pub(super) const WALK_DIMENSION: Dimension = Dimension {
    name: "walk",
    values: &[
        DimensionValue {
            id: FamilyId("walk_clipped"),
        },
        DimensionValue {
            id: FamilyId("walk_uniform"),
        },
    ],
};

const COLLAB_DIMENSIONS: &[Dimension] = &[
    CENTRE_DIMENSION,
    BATCHED_DIMENSION,
    GROUPS_DIMENSION,
    WALK_DIMENSION,
];

// Keeps each dimension's families in step with its options.
const _: () = assert!(
    CENTRE_DIMENSION.values.len() == CENTRE_OPTIONS.as_slice().len()
        && BATCHED_DIMENSION.values.len() == BATCHED_OPTIONS.as_slice().len()
        && GROUPS_DIMENSION.values.len() == GROUP_OPTIONS.as_slice().len()
        && WALK_DIMENSION.values.len() == WALK_OPTIONS.as_slice().len(),
    "every collab dimension must have one family per option"
);

/// The index of `option` in `options`.
fn option_index<T: PartialEq>(options: &[T], option: &T) -> usize {
    let position = options.iter().position(|candidate| candidate == option);
    position.expect("every collab variant takes listed options")
}

pub(super) fn collab_value_of(variant: CollabVariant, dimension: usize) -> usize {
    match dimension {
        0 => option_index(&CENTRE_OPTIONS, &variant.centre),
        1 => option_index(&BATCHED_OPTIONS, &variant.batched),
        2 => option_index(&GROUP_OPTIONS, &variant.groups),
        3 => option_index(&WALK_OPTIONS, &variant.walk),
        _ => panic!("collab has four dimensions"),
    }
}

/// The variant with the given centre, batched, group and walk option indices, or `None` if the
/// kernel does not build it.
pub(super) fn collab_compose(values: &[usize]) -> Option<CollabVariant> {
    let &[centre, batched, groups, walk] = values else {
        panic!("a collab variant takes four option indices");
    };

    let centre = CENTRE_OPTIONS[centre];
    let batched = BATCHED_OPTIONS[batched];
    if !builds(centre, batched) {
        return None;
    }

    Some(CollabVariant {
        groups: GROUP_OPTIONS[groups],
        walk: WALK_OPTIONS[walk],
        centre,
        batched,
    })
}

/// Every listed variant's stored name, in [VARIANTS] order.
static NAMES: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    VARIANTS
        .iter()
        .map(|&variant| {
            let name = variant_name(variant);
            let leaked: &'static str = name.leak();
            leaked
        })
        .collect()
});

const fn listed_variants() -> [CollabVariant; VARIANT_COUNT] {
    let mut variants = [CollabVariant::BASELINE; VARIANT_COUNT];
    let mut next = 0;
    let mut group_index = 0;

    while group_index < GROUP_OPTIONS.as_slice().len() {
        let mut walk_index = 0;

        while walk_index < WALK_OPTIONS.as_slice().len() {
            let mut centre_index = 0;

            while centre_index < CENTRE_OPTIONS.as_slice().len() {
                let mut batched_index = 0;

                while batched_index < BATCHED_OPTIONS.as_slice().len() {
                    let centre = CENTRE_OPTIONS[centre_index];
                    let batched = BATCHED_OPTIONS[batched_index];

                    if builds(centre, batched) {
                        variants[next] = CollabVariant {
                            groups: GROUP_OPTIONS[group_index],
                            walk: WALK_OPTIONS[walk_index],
                            centre,
                            batched,
                        };
                        next += 1;
                    }

                    batched_index += 1;
                }

                centre_index += 1;
            }

            walk_index += 1;
        }

        group_index += 1;
    }

    variants
}

/// `groups<g>_<walk>` with the centre's suffix and `_batched` where they apply, for example
/// `groups8_uniform_tiled_batched`.
fn variant_name(variant: CollabVariant) -> String {
    let walk = variant.walk.name();
    let centre = variant.centre.name_suffix();
    let batched = if variant.batched { "_batched" } else { "" };
    format!("groups{}_{walk}{centre}{batched}", variant.groups)
}

impl SiteCandidate for CollabVariant {
    const SITE: &'static str = COLLAB_FUSED;
    const ALL: &'static [Self] = &VARIANTS;

    fn name(self) -> &'static str {
        let position = VARIANTS.iter().position(|&variant| variant == self);
        let index = position.expect("every collab candidate is a listed variant");
        NAMES[index]
    }

    fn fidelity(self) -> Fidelity {
        Fidelity::Exact
    }

    fn families() -> Families<Self> {
        Families::Dimensions(DimensionFamilies {
            dimensions: COLLAB_DIMENSIONS,
            value_of: collab_value_of,
            compose: collab_compose,
        })
    }
}

/// The buffers `collab_fused` reads, with the element count it binds for each.
#[derive(Debug, Clone)]
pub struct CollabInputs {
    pub ring: Handle,
    pub ring_len: usize,
    /// The f16 copy of the ring when the f16 search runs, otherwise a placeholder never read.
    pub search_ring: Handle,
    pub search_len: usize,
    pub mv_field: Handle,
    pub mv_len: usize,
    pub confidence: Handle,
    pub conf_len: usize,
    pub neighbour_slots: Handle,
    pub neighbour_slots_len: usize,
    /// The derived noise buffer.
    pub noise: Handle,
    /// One log gain table per channel, read only with the colour gains on.
    pub colour_gains: Handle,
    pub colour_gains_len: usize,
    /// The centre frame's block means, read only with the colour gains on.
    pub colour_means: Handle,
    pub colour_means_len: usize,
    /// The luma noise level of each 8x8 cell, with NaN where a cell has none.
    pub noise_map: Handle,
    pub noise_map_len: usize,
    /// Eight profile values.
    pub dct_profile: Handle,
    /// [PATCH_SIZE](crate::collab::PATCH_SIZE) taps.
    pub kaiser: Handle,
    /// The centre frame's grain autocovariance, 64 values, read only with grain matching on.
    pub grain_autocov: Handle,
}

/// The runtime values `collab_fused` reads.
#[derive(Debug, Clone, Copy)]
pub struct CollabValues {
    pub centre_slot: u32,
    pub c_min: f32,
    pub lambda_ht: f32,
    pub accum_scale: f32,
    pub pool_ratio: f32,
    /// The factor from a normalised sample to the 8-bit scale of the colour tables.
    pub colour_scale: f32,
    /// Whether the thresholds scale by the colour gains.
    pub colour_on: bool,
}

/// The compile-time geometry and switches `collab_fused` is built for.
#[derive(Debug, Clone, Copy)]
pub struct CollabShape {
    pub f16_search: bool,
    pub radius: u32,
    pub grid_frames: u32,
    pub mv_stride: u32,
    pub conf_stride: u32,
    pub blk_step: u32,
    pub blksize: u32,
    pub blocks_x: u32,
    pub blocks_y: u32,
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub spatial_radius: u32,
    pub refs_x: u32,
    pub refs_y: u32,
    pub pooled: bool,
    /// Whether the centre search removes the grain's expected share from each distance.
    pub grain_matching: bool,
    /// Only `Walk::Uniform` may run, on CUDA and on devices without independent thread scheduling.
    pub uniform_walk_only: bool,
}

/// The fixed-point accumulator rings and group weights `collab_fused` writes.
#[derive(Debug, Clone)]
pub struct CollabOutputs {
    pub accum: Handle,
    pub wsum: Handle,
    pub group_weight: Handle,
    pub accum_len: usize,
    pub wsum_len: usize,
    /// Reference patches, one group weight each.
    pub refs: usize,
}

impl CollabOutputs {
    /// Every buffer a filter pass writes.
    pub(crate) fn handles(&self) -> Vec<Handle> {
        vec![self.accum.clone(), self.wsum.clone(), self.group_weight.clone()]
    }
}

/// One `collab_fused` pass, with its candidate distances read as `S`.
#[derive(Clone)]
pub struct CollabSite<S: Float> {
    pub client: Client,
    pub inputs: CollabInputs,
    pub values: CollabValues,
    pub shape: CollabShape,
    pub outputs: CollabOutputs,
    pub search: PhantomData<S>,
}

impl<S: Float> VariantSite for CollabSite<S> {
    type Candidate = CollabVariant;
    type Outputs = CollabOutputs;

    const PRESCREEN: bool = true;
    const COPIES: bool = true;

    fn client(&self) -> &Client {
        &self.client
    }

    fn key(&self) -> SiteKey {
        let shape = &self.shape;
        let builder = collab_key_builder(COLLAB_FUSED, shape)
            .param("pooled", u8::from(shape.pooled))
            .param("f16", u8::from(shape.f16_search))
            .param("grain", u8::from(shape.grain_matching));

        builder.build()
    }

    /// The exact compile-time shape and the search type, which the bucketed key leaves out.
    fn compile_identity(&self) -> String {
        let search = std::any::type_name::<S>();
        format!("{:?}|{search}", self.shape)
    }

    fn shape(&self, candidate: CollabVariant) -> LaunchShape {
        let lanes = candidate.lanes();
        LaunchShape { x: lanes, y: 1 }
    }

    fn shared_bytes(&self, candidate: CollabVariant) -> usize {
        let search_bytes = size_of::<S>();
        candidate.shared_bytes(self.shape.spatial_radius, self.shape.channels, search_bytes)
    }

    fn min_plane_size(&self, _candidate: CollabVariant) -> u32 {
        GROUP_LANES
    }

    fn output_handles(&self, outputs: &CollabOutputs) -> Vec<Handle> {
        outputs.handles()
    }

    fn launch(&self, candidate: CollabVariant, outputs: &CollabOutputs) {
        let cubes_x = fused_cubes_x(self.shape.width, candidate.groups);
        let cube_count = CubeCount::new_2d(cubes_x, self.shape.refs_y);

        self.dispatch(candidate, outputs, cube_count);
    }

    /// A launch with no cubes.
    ///
    /// This compiles and caches the kernel without running it, since the dispatch counts no cubes.
    fn compile_only(&self, candidate: CollabVariant, outputs: &CollabOutputs) {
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
        let blank_inputs = blank_collab_inputs(client);
        let blank_outputs = blank_collab_outputs(client);

        Some(Self {
            client: client.clone(),
            inputs: blank_inputs,
            outputs: blank_outputs,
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

    fn baseline(&self) -> CollabVariant {
        CollabVariant::baseline_for(self.shape.uniform_walk_only)
    }

    fn legal(&self, candidate: CollabVariant, _limits: &DeviceLimits, legality: &Legality) -> bool {
        let uniform_only = self.shape.uniform_walk_only || legality.uniform_walk_only;
        candidate.runs_where(uniform_only)
    }
}

impl<S: Float> CollabSite<S> {
    /// Launches `candidate` over `cube_count` cubes.
    fn dispatch(&self, candidate: CollabVariant, outputs: &CollabOutputs, cube_count: CubeCount) {
        let lanes = candidate.lanes();
        let inputs = &self.inputs;
        let values = &self.values;
        let shape = &self.shape;
        let cube_dim = CubeDim::new_1d(lanes);

        let ring = bind(&inputs.ring, inputs.ring_len);
        let ring_scalar = bind(&inputs.ring, inputs.ring_len);
        let search_ring = bind(&inputs.search_ring, inputs.search_len);
        let mv_field = bind(&inputs.mv_field, inputs.mv_len);
        let confidence = bind(&inputs.confidence, inputs.conf_len);
        let neighbour_slots = bind(&inputs.neighbour_slots, inputs.neighbour_slots_len);
        let noise = bind(&inputs.noise, DERIVED_WORDS as usize);
        let colour_gains = bind(&inputs.colour_gains, inputs.colour_gains_len);
        let colour_means = bind(&inputs.colour_means, inputs.colour_means_len);
        let noise_map = bind(&inputs.noise_map, inputs.noise_map_len);
        let dct_profile = bind(&inputs.dct_profile, 8);
        let kaiser = bind(&inputs.kaiser, PATCH_SIZE as usize);
        let grain_autocov = bind(&inputs.grain_autocov, GRAIN_AUTOCOV_WORDS as usize);
        let accum = bind(&outputs.accum, outputs.accum_len);
        let wsum = bind(&outputs.wsum, outputs.wsum_len);
        let group_weight = bind(&outputs.group_weight, outputs.refs);
        let colour_on = u32::from(values.colour_on);

        unsafe {
            collab_fused::launch_unchecked::<S>(
                &self.client,
                cube_count,
                cube_dim,
                shape.channels as usize,
                ring,
                ring_scalar,
                search_ring,
                mv_field,
                confidence,
                neighbour_slots,
                noise,
                colour_gains,
                colour_means,
                noise_map,
                dct_profile,
                kaiser,
                grain_autocov,
                accum,
                wsum,
                group_weight,
                values.centre_slot,
                values.c_min,
                values.lambda_ht,
                values.accum_scale,
                values.colour_scale,
                colour_on,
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
                values.pool_ratio,
                shape.pooled,
                shape.grain_matching,
                candidate,
            );
        }
    }
}

/// The key fields every collab site shares, for the site `site`.
pub(crate) fn collab_key_builder(site: &'static str, shape: &CollabShape) -> SiteKeyBuilder {
    SiteKey::builder(site, shape.width, shape.height)
        .param("ch", shape.channels)
        .param("radius", shape.radius)
        .param("grid", shape.grid_frames)
        .param("blksize", shape.blksize)
        .param("step", shape.blk_step)
        .param("spatial", shape.spatial_radius)
}

/// Freshly allocated outputs shaped like `outputs`, zeroed on the GPU.
pub(crate) fn scratch_collab_outputs(client: &Client, outputs: &CollabOutputs) -> CollabOutputs {
    let accum = client.empty(outputs.accum_len * size_of::<i32>());
    let wsum = client.empty(outputs.wsum_len * size_of::<i32>());
    let group_weight = client.empty(outputs.refs * size_of::<f32>());
    let scratch = CollabOutputs {
        accum,
        wsum,
        group_weight,
        ..outputs.clone()
    };

    clear_collab_outputs(client, &scratch);
    scratch
}

pub(crate) fn clear_collab_outputs(client: &Client, outputs: &CollabOutputs) {
    zero_words(client, &outputs.accum, outputs.accum_len);
    zero_words(client, &outputs.wsum, outputs.wsum_len);
    zero_words(client, &outputs.group_weight, outputs.refs);
}

/// Inputs for a copy that only compiles, with one word in each frame-sized buffer.
///
/// The small fixed-size tables keep their sizes.
pub(crate) fn blank_collab_inputs(client: &Client) -> CollabInputs {
    CollabInputs {
        ring: zeroed_words(client, 1),
        ring_len: 1,
        search_ring: zeroed_words(client, 1),
        search_len: 1,
        mv_field: zeroed_words(client, 1),
        mv_len: 1,
        confidence: zeroed_words(client, 1),
        conf_len: 1,
        neighbour_slots: zeroed_words(client, 1),
        neighbour_slots_len: 1,
        noise: zeroed_words(client, DERIVED_WORDS as usize),
        colour_gains: zeroed_words(client, 1),
        colour_gains_len: 1,
        colour_means: zeroed_words(client, 1),
        colour_means_len: 1,
        noise_map: zeroed_words(client, 1),
        noise_map_len: 1,
        dct_profile: zeroed_words(client, 8),
        kaiser: zeroed_words(client, PATCH_SIZE as usize),
        grain_autocov: zeroed_words(client, GRAIN_AUTOCOV_WORDS as usize),
    }
}

/// Outputs for a copy that only compiles, one element each.
pub(crate) fn blank_collab_outputs(client: &Client) -> CollabOutputs {
    CollabOutputs {
        accum: zeroed_words(client, 1),
        wsum: zeroed_words(client, 1),
        group_weight: zeroed_words(client, 1),
        accum_len: 1,
        wsum_len: 1,
        refs: 1,
    }
}

/// Reads both sets of collab outputs back and judges the accumulators and group weights under
/// `fidelity`.
pub fn compare_collab_outputs(
    client: &Client,
    baseline: &CollabOutputs,
    candidate: &CollabOutputs,
    fidelity: Fidelity,
) -> Result<CompareResult, anyhow::Error> {
    let expected_accum = read_i32(client, &baseline.accum, baseline.accum_len)?;
    let actual_accum = read_i32(client, &candidate.accum, candidate.accum_len)?;
    let expected_wsum = read_i32(client, &baseline.wsum, baseline.wsum_len)?;
    let actual_wsum = read_i32(client, &candidate.wsum, candidate.wsum_len)?;
    let expected_weight = read_f32(client, &baseline.group_weight, baseline.refs)?;
    let actual_weight = read_f32(client, &candidate.group_weight, candidate.refs)?;

    let accum_diff = diff_integers(&expected_accum, &actual_accum);
    let wsum_diff = diff_integers(&expected_wsum, &actual_wsum);
    let weight_diff = diff_plane(&expected_weight, &actual_weight);
    let verdict = fidelity.judge(&[accum_diff, wsum_diff, weight_diff]);

    Ok(verdict)
}

/// The buffers a rust-gpu collab pass reads.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone)]
pub struct GpuCollabInputs {
    /// Interleaved f32 frame ring, `width * height * channels` words per slot.
    pub ring: GpuBuffer,
    /// Optional f16 copy of `ring` for half-precision search, or `None` for f32 search.
    pub search_ring: Option<GpuBuffer>,
    /// Motion vectors, `mv_stride` words per neighbour.
    pub mv_field: GpuBuffer,
    /// Block confidences, `conf_stride` words per neighbour.
    pub confidence: GpuBuffer,
    /// Ring slot index of each temporal neighbour, `2 * radius` words.
    pub neighbour_slots: GpuBuffer,
    /// Derived noise buffer.
    pub noise: GpuBuffer,
    /// One log gain table per chroma channel, when chroma colour gains are bound.
    pub colour_gains: Option<GpuBuffer>,
    /// Centre frame's block means, when chroma colour gains are bound.
    pub colour_means: Option<GpuBuffer>,
    /// Luma noise level of each 8x8 cell, when luma reads a cell map.
    pub noise_map: Option<GpuBuffer>,
    /// Eight DCT noise profile values.
    pub dct_profile: GpuBuffer,
    /// [PATCH_SIZE](crate::collab::PATCH_SIZE) aggregation window taps.
    pub kaiser: GpuBuffer,
    /// Luma grain autocovariance table, or `None` when grain matching is off.
    pub grain_autocov: Option<GpuBuffer>,
}

/// The fixed-point accumulator rings and group weights a rust-gpu collab pass writes.
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone)]
pub struct GpuCollabOutputs {
    /// Every region's fixed-point weighted values, `channels` words per pixel.
    pub accum: GpuBuffer,
    /// Every region's patch-weight map, one word per pixel.
    pub wsum: GpuBuffer,
    /// One inverse-variance group weight per reference patch.
    pub group_weight: GpuBuffer,
    /// Elements in `accum`.
    pub accum_len: usize,
    /// Elements in `wsum`.
    pub wsum_len: usize,
    /// Reference patches, one group weight each.
    pub refs: usize,
}

/// One `collab_fused` pass on [GpuClient](crate::gpu::GpuClient).
#[cfg(any(feature = "vulkan", feature = "metal"))]
#[derive(Clone)]
pub struct GpuCollabSite {
    /// The rust-gpu client the site launches on.
    pub client: GpuClient,
    /// Input buffers for the pass.
    pub inputs: GpuCollabInputs,
    /// Runtime scalar parameters for the pass.
    pub values: CollabValues,
    /// Compile-time geometry and switches for the pass.
    pub shape: CollabShape,
    /// Output accumulator and group-weight buffers.
    pub outputs: GpuCollabOutputs,
    /// Radius bucket covering `shape.spatial_radius`.
    bucket: RadiusBucket,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl GpuCollabSite {
    /// Validates `shape.spatial_radius` against the radius buckets and builds a [GpuCollabSite].
    pub fn new(
        client: GpuClient,
        inputs: GpuCollabInputs,
        values: CollabValues,
        shape: CollabShape,
        outputs: GpuCollabOutputs,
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

    fn entry_key(&self, candidate: CollabVariant) -> CollabEntryKey {
        let tiled = candidate.centre == Centre::Tiled;
        let bucket = if tiled || self.shape.channels == 1 {
            Some(self.bucket)
        } else {
            None
        };

        CollabEntryKey {
            kind: CollabKind::Fused,
            groups: candidate.groups,
            channels: self.shape.channels,
            search: self.search_type(),
            tiled,
            bucket,
        }
    }
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl GpuVariantSite for GpuCollabSite {
    type Candidate = CollabVariant;
    type Outputs = GpuCollabOutputs;

    const PRESCREEN: bool = true;

    fn client(&self) -> &GpuClient {
        &self.client
    }

    fn key(&self) -> SiteKey {
        let shape = &self.shape;
        let builder = collab_key_builder(COLLAB_FUSED, shape)
            .param("pooled", u8::from(shape.pooled))
            .param("f16", u8::from(shape.f16_search))
            .param("grain", u8::from(shape.grain_matching));

        builder.build()
    }

    fn shape(&self, candidate: CollabVariant) -> LaunchShape {
        let lanes = candidate.lanes();
        LaunchShape { x: lanes, y: 1 }
    }

    fn shared_bytes(&self, candidate: CollabVariant) -> usize {
        let key = self.entry_key(candidate);
        collab_entry_shared_bytes(key)
    }

    fn min_plane_size(&self, _candidate: CollabVariant) -> u32 {
        GROUP_LANES
    }

    fn entry(&self, candidate: CollabVariant) -> &'static KernelEntry {
        let search = self.search_type();
        let found = fused_kernel(self.shape.channels, self.shape.spatial_radius, search, candidate);
        found.expect("legal collab_fused candidate has an emitted entry")
    }

    fn spec(&self, candidate: CollabVariant) -> Vec<u32> {
        let entry = self.entry(candidate);
        fused_spec(entry, &self.shape, candidate)
    }

    fn launch(&self, candidate: CollabVariant, outputs: &GpuCollabOutputs) -> Result<(), GpuError> {
        let inputs = &self.inputs;
        let values = &self.values;
        let shape = &self.shape;
        let launch = CollabFusedLaunch {
            ring: &inputs.ring,
            search_ring: inputs.search_ring.as_ref(),
            mv_field: &inputs.mv_field,
            confidence: &inputs.confidence,
            neighbour_slots: &inputs.neighbour_slots,
            noise: &inputs.noise,
            colour_gains: inputs.colour_gains.as_ref(),
            colour_means: inputs.colour_means.as_ref(),
            noise_map: inputs.noise_map.as_ref(),
            dct_profile: &inputs.dct_profile,
            kaiser: &inputs.kaiser,
            grain_autocov: inputs.grain_autocov.as_ref(),
            accum: &outputs.accum,
            wsum: &outputs.wsum,
            group_weight: &outputs.group_weight,
            centre_slot: values.centre_slot,
            c_min: values.c_min,
            lambda_ht: values.lambda_ht,
            accum_scale: values.accum_scale,
            colour_scale: values.colour_scale,
            colour_on: values.colour_on,
            pool_ratio: values.pool_ratio,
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
            pooled: shape.pooled,
        };

        self.client.run_collab_fused(&launch, candidate)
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

    fn baseline(&self) -> CollabVariant {
        CollabVariant::baseline_for(self.shape.uniform_walk_only)
    }

    fn legal(&self, candidate: CollabVariant, limits: &DeviceLimits, legality: &Legality) -> bool {
        let uniform_only = self.shape.uniform_walk_only || legality.uniform_walk_only;
        if !candidate.runs_where(uniform_only) {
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

/// Allocates zeroed collab accumulator and weight buffers shaped like `outputs`.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn scratch_gpu_collab_outputs(
    client: &GpuClient,
    outputs: &GpuCollabOutputs,
) -> Result<GpuCollabOutputs, GpuError> {
    let accum = client.alloc(outputs.accum_len as u64 * WORD_BYTES)?;
    let wsum = client.alloc(outputs.wsum_len as u64 * WORD_BYTES)?;
    let group_weight = client.alloc(outputs.refs as u64 * WORD_BYTES)?;
    let scratch = GpuCollabOutputs {
        accum,
        wsum,
        group_weight,
        ..outputs.clone()
    };

    clear_gpu_collab_outputs(client, &scratch)?;
    Ok(scratch)
}

/// Zeroes every word of `outputs` on the GPU.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn clear_gpu_collab_outputs(
    client: &GpuClient,
    outputs: &GpuCollabOutputs,
) -> Result<(), GpuError> {
    let accum = outputs.accum.whole();
    let wsum = outputs.wsum.whole();
    let group_weight = outputs.group_weight.whole();
    gpu_zero_words(client, accum)?;
    gpu_zero_words(client, wsum)?;
    gpu_zero_words(client, group_weight)?;

    Ok(())
}

/// Reads `outputs` back as raw 32-bit word planes for exact bit comparison.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn read_gpu_collab_planes(
    client: &GpuClient,
    outputs: &GpuCollabOutputs,
) -> Result<Vec<Vec<f32>>, GpuError> {
    let accum: Vec<f32> = client.read(&outputs.accum)?;
    let wsum: Vec<f32> = client.read(&outputs.wsum)?;
    let group_weight: Vec<f32> = client.read(&outputs.group_weight)?;

    Ok(vec![accum, wsum, group_weight])
}
