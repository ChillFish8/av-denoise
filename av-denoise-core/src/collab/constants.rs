use super::geometry::BASELINE_GROUPS;
use super::{MAX_K, PATCH_SIZE, STEP};

/// Lanes in one group, one per patch column.
pub const GROUP_LANES: u32 = 8;

/// Floats in each group's stride-9 ping-pong transpose region.
pub const TRANSPOSE_STRIDE9_PINGPONG_FLOATS: u32 = 144;

/// Double-buffered quad-sum floats shared by strip-shared `collab_search`.
pub const STRIP_SHARED_QUAD_FLOATS: u32 = 18;

/// Reference patches per workgroup along each axis in sliding-box `collab_search`.
pub const SLIDING_BOX_REFS_SIDE: u32 = 7;

/// Pixels in the 32x32 staged reference tile of sliding-box `collab_search`.
pub const SLIDING_BOX_TILE_PIXELS: u32 = 32 * 32;

/// Double-buffered sub-block SSD floats shared by sliding-box `collab_search`.
pub const SLIDING_BOX_SUB_FLOATS: u32 = 128;

/// Reference patches per workgroup along the horizontal axis in wide sliding-box `collab_search`.
pub const SLIDING_BOX_WIDE_REFS_X: u32 = 15;

/// Reference patches per workgroup along the vertical axis in wide sliding-box `collab_search`.
pub const SLIDING_BOX_WIDE_REFS_Y: u32 = 7;

/// Threads per workgroup in wide sliding-box `collab_search`.
pub const SLIDING_BOX_WIDE_THREADS: u32 = 128;

/// Pixels in the padded 84x50 candidate tile of wide sliding-box `collab_search`.
pub const SLIDING_BOX_WIDE_CAND_PIXELS: u32 = 84 * 50;

/// Double-buffered 2-row 4-offset sub-block SSD floats shared by generic wide sliding-box `collab_search`.
pub const SLIDING_BOX_WIDE_SUB_FLOATS: u32 = 1792;

/// Double-buffered 2-row 4-offset 3-seam sub-block SSD floats shared by Wave32 wide sliding-box `collab_search`.
pub const SLIDING_BOX_WIDE_W32_SUB_FLOATS: u32 = 768;

/// Reference patches per workgroup along the horizontal axis in Wave64 single-wave sliding-box `collab_search`.
pub const SLIDING_BOX_WIDE_W64_REFS_X: u32 = 7;

/// Threads per workgroup in Wave64 single-wave sliding-box `collab_search`.
pub const SLIDING_BOX_WIDE_W64_THREADS: u32 = 64;

/// Pixels in the padded 52x50 candidate tile of Wave64 single-wave sliding-box `collab_search`.
pub const SLIDING_BOX_WIDE_W64_CAND_PIXELS: u32 = 52 * 50;

/// Dummy sub-block SSD float buffer of Wave64 single-wave sliding-box `collab_search`.
pub const SLIDING_BOX_WIDE_W64_SUB_FLOATS: u32 = 1;

/// Reference patches per workgroup along the horizontal axis in exact wide `collab_search`.
pub const SLIDING_BOX_EXACT_REFS_X: u32 = 7;

/// Reference patches per workgroup along the vertical axis in exact wide `collab_search`.
pub const SLIDING_BOX_EXACT_REFS_Y: u32 = 8;

/// Threads per workgroup in exact wide `collab_search`.
pub const SLIDING_BOX_EXACT_THREADS: u32 = 128;

/// Pixels in the padded 52x54 candidate tile of exact wide `collab_search`.
pub const SLIDING_BOX_EXACT_CAND_PIXELS: u32 = 52 * 54;

/// Wide centre member words shared before the standard eight-lane finisher.
pub const SLIDING_BOX_EXACT_MEMBER_WORDS: u32 = SLIDING_BOX_EXACT_REFS_X * SLIDING_BOX_EXACT_REFS_Y * MAX_K;

/// How the split collaborative filter transposes 8x8 blocks between the two 1D DCT passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FilterTranspose {
    /// Subgroup XOR shuffles with no shared memory or barriers.
    Shuffle,
    /// Bank-conflict-free stride-9 ping-pong shared memory with subgroup barriers.
    Lds,
}

/// Words per reference in the member buffer, the eight members and the group word.
pub const MEMBER_WORDS: u32 = MAX_K + 1;

/// How the searches walk their candidate rectangles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Walk {
    /// Each group walks its own rectangle, clipped to the frame, and leaves when it is done.
    Clipped,
    /// Every group walks the full comptime span of its rectangle and masks the positions past the
    /// clip, so every group in a plane takes the same turns. A plane-wide vote skips the positions no
    /// group needs.
    Uniform,
}

impl Walk {
    /// The walk's part of a variant's stored name.
    pub fn name(self) -> &'static str {
        match self {
            Walk::Clipped => "clipped",
            Walk::Uniform => "uniform",
        }
    }
}

/// Where the centre search reads its candidates from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Centre {
    /// Straight from the frame ring in global memory.
    Global,
    /// From a shared tile holding the union of the cube's search windows, loaded once per cube.
    Tiled,
    /// Walks the centre window column by column, keeping each lane's eight rows in registers.
    Sliding,
    /// Shares 36 unique column partials across eight horizontal references via a 72-byte LDS buffer.
    StripShared,
    /// Shares 4x4 sub-block SSDs across a 7x7 grid of overlapping references in offset-major order.
    SlidingBox,
    /// Shares 4x4 sub-block SSDs across a 15x7 grid reading from an LDS candidate tile.
    SlidingBoxWide,
    /// Shares 4x4 sub-block SSDs across a 15x7 grid using Wave32 intra-wave row shuffles and 3-seam LDS.
    SlidingBoxWideW32,
    /// Shares 4x4 sub-block SSDs across a 7x7 grid in one Wave64 subgroup with zero loop barriers.
    SlidingBoxWideW64,
    /// Shares exact two-column SSDs across a 7x8 grid reading from an LDS candidate tile.
    SlidingBoxExact,
}

impl Centre {
    /// The centre's part of a variant's stored name, empty for the global baseline.
    pub fn name_suffix(self) -> &'static str {
        match self {
            Centre::Global => "",
            Centre::Tiled => "_tiled",
            Centre::Sliding => "_sliding",
            Centre::StripShared => "_strip_shared",
            Centre::SlidingBox => "_sliding_box",
            Centre::SlidingBoxWide => "_sliding_box_wide",
            Centre::SlidingBoxWideW32 => "_sliding_box_wide_w32",
            Centre::SlidingBoxWideW64 => "_sliding_box_wide_w64",
            Centre::SlidingBoxExact => "_sliding_box_exact",
        }
    }
}

/// Width in pixels of the centre tile for `groups` references `STEP` apart.
pub fn tile_width(groups: u32, spatial_radius: u32) -> u32 {
    (groups - 1) * STEP + 2 * spatial_radius + PATCH_SIZE
}

/// Height in pixels of the centre tile.
pub fn tile_height(spatial_radius: u32) -> u32 {
    2 * spatial_radius + PATCH_SIZE
}

/// One compiled form of `collab_fused`.
///
/// Every variant gives bit identical output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CollabVariant {
    /// Reference patches per cube, one 8-lane group each.
    pub groups: u32,
    pub walk: Walk,
    /// Where the centre search reads its candidates from.
    pub centre: Centre,
    /// Whether the centre search scores 8 candidates per round of shuffles.
    pub batched: bool,
}

impl CollabVariant {
    /// The untuned variant on a runtime that runs the clipped walk.
    pub const BASELINE: CollabVariant = CollabVariant {
        groups: BASELINE_GROUPS,
        walk: Walk::Clipped,
        centre: Centre::Global,
        batched: false,
    };

    /// The untuned variant, with the uniform walk where `uniform_only` is set.
    pub fn baseline_for(uniform_only: bool) -> CollabVariant {
        if uniform_only {
            return CollabVariant {
                walk: Walk::Uniform,
                ..CollabVariant::BASELINE
            };
        }

        CollabVariant::BASELINE
    }

    /// Whether this variant can run on a runtime where `uniform_only` is set.
    pub fn runs_where(self, uniform_only: bool) -> bool {
        !uniform_only || self.walk == Walk::Uniform
    }

    /// Threads in one cube.
    pub fn lanes(self) -> u32 {
        GROUP_LANES * self.groups
    }
}

/// The floor the filter passes to `safe_reciprocal` when turning a retained variance sum into a
/// group weight.
///
/// It caps a group weight at `1 / RECIPROCAL_FLOOR`, the bound [weight_scale] needs to fit the
/// weights into a fixed-point accumulator.
pub const RECIPROCAL_FLOOR: f32 = 1e-12;

/// Entry `(row, col)` of the orthonormal 8-point DCT-II basis.
///
/// It is `c_row * cos(PI * (2 * col + 1) * row / 16)`, with `c_0 = 1 / sqrt(8)` and `c_row = 0.5`
/// otherwise. The basis is orthonormal, so its transpose is its inverse.
pub(crate) fn dct8_basis(row: u32, col: u32) -> f64 {
    let row_scale = if row == 0 { 1.0 / 8.0f64.sqrt() } else { 0.5 };
    let angle = std::f64::consts::PI * (2.0 * col as f64 + 1.0) * row as f64 / 16.0;
    row_scale * angle.cos()
}

/// The per-DCT-frequency variance multiplier for a residual whose covariance falls off as `rho^d`.
///
/// `g(u) = sum_i sum_j B_u(i) * B_u(j) * rho^|i-j|`, where `B_u` is row `u` of [dct8_basis], and a
/// coefficient at `(u, v)` scales by `g(u) * g(v)`. The basis is orthonormal, so `sum_u g(u) = 8`
/// and the total variance is unchanged. `rho <= 0` returns exactly `[1.0; 8]`, because the float
/// sum lands a few bits off and an unshaped caller needs a bit-exact result.
pub fn dct_noise_profile(rho: f32) -> [f32; 8] {
    if rho <= 0.0 {
        return [1.0; 8];
    }

    let rho = rho as f64;
    let mut basis = [[0.0f64; 8]; 8];
    for (row, entries) in basis.iter_mut().enumerate() {
        for (col, entry) in entries.iter_mut().enumerate() {
            *entry = dct8_basis(row as u32, col as u32);
        }
    }

    let mut profile = [0.0f32; 8];
    for (u, slot) in profile.iter_mut().enumerate() {
        let mut sum = 0.0f64;
        for (i, &basis_i) in basis[u].iter().enumerate() {
            for (j, &basis_j) in basis[u].iter().enumerate() {
                let distance = (i as i32 - j as i32).abs();
                sum += basis_i * basis_j * rho.powi(distance);
            }
        }
        *slot = sum as f32;
    }

    profile
}

/// The fixed-point scale a single-frame accumulator counts in.
///
/// The accumulators hold fixed-point integers because integer atomics are much faster than float
/// atomics on most GPUs. `2^19` is the largest power of two that keeps the worst case well inside
/// `i32`. One pass covers a pixel with at most 392 member patches (49 step-grid references times
/// `MAX_K`), each weighted by at most 1 and clamped to [ACCUM_CLAMP], so the accumulator peaks
/// near `1.03e9`, about half of `i32::MAX`. One unit is `1.9e-6`, well under the `2.4e-4` one
/// 12-bit code level spans. `wsum` peaks at the same place because [WEIGHT_GAIN] trades the
/// weight's smaller bound for exactly that much scale.
///
/// A cross-frame ring uses [cross_frame_accum_scale] instead. Either scale cancels in
/// `collab_normalise`, which divides one accumulator by the other.
#[cfg(test)]
pub const ACCUM_SCALE: f32 = 524_288.0;

/// The headroom `cross_frame_accum_scale` leaves under `i32::MAX`, matching the two-fold margin
/// of [ACCUM_SCALE].
pub(crate) const CROSS_FRAME_SAFETY_FACTOR: f64 = 2.0;

/// The fixed-point scale for the cross-frame accumulator ring, in place of [ACCUM_SCALE].
///
/// Large radii push the worst case past `i32::MAX`, and one constant small enough for them would
/// waste precision at common radii, so the scale is derived per configuration. Along one axis at
/// most `((PATCH_SIZE - 1) + 2 * spatial_radius) / STEP + 1` step-grid references can reach a
/// pixel, and each brings `MAX_K` members. A region collects up to `4 * temporal_radius + 1`
/// passes, the steady `2 * temporal_radius + 1` plus `temporal_radius` head and tail passes when a
/// short scene puts one frame in both edge rings.
///
/// Each contribution is weighted by at most 1 and clamped to [ACCUM_CLAMP], and `wsum` fits the
/// same budget through [WEIGHT_CLAMP] and [WEIGHT_GAIN]. The result is the largest power of two
/// that keeps the worst case under half of `i32::MAX`.
pub fn cross_frame_accum_scale(spatial_radius: u32, temporal_radius: u32) -> f32 {
    let refs_per_axis = ((PATCH_SIZE - 1) + 2 * spatial_radius) / STEP + 1;
    let contribs_per_pass = refs_per_axis as f64 * refs_per_axis as f64 * MAX_K as f64;
    let passes = (4 * temporal_radius + 1) as f64;
    let max_raw_value = contribs_per_pass * passes * ACCUM_CLAMP as f64;

    let budget = i32::MAX as f64 / CROSS_FRAME_SAFETY_FACTOR;
    let exponent = (budget / max_raw_value).log2().floor();
    let scale = 2f64.powf(exponent);

    debug_assert!(
        scale * max_raw_value <= budget,
        "cross_frame_accum_scale({spatial_radius}, {temporal_radius}) picked {scale}, which \
         does not keep the worst-case accumulator value under the safety budget",
    );

    scale as f32
}

/// The magnitude a filtered value is clamped to before it enters the accumulator.
///
/// The filter shrinks coefficients of input already between 0 and 1, so a value this large means
/// the filter has gone wrong. The clamp makes the accumulator saturate instead of overflowing
/// `i32` into a wildly wrong pixel.
pub const ACCUM_CLAMP: f32 = 5.0;

/// The constant every group weight is multiplied by so it lands in a fixed-point-friendly band.
///
/// A group weight is `1 / sum(retained coefficient variance)`, which tracks `1 / sigma^2` and
/// spans too wide a range for fixed point. Aggregation computes `sum(w * x) / sum(w)`, so a factor
/// common to every weight cancels exactly.
///
/// The filter always keeps the group DC, whose variance `sigma^2 * g_max^2` is the smallest
/// retained sum, so dividing by it bounds the weight above by 1, the bound [WEIGHT_CLAMP] relies
/// on. A group of 512 coefficients sums to at most `512 * sigma^2 * g_max^2`, so the weight lies
/// between `1/512` and 1. Below [RECIPROCAL_FLOOR] every weight saturates at
/// `1 / RECIPROCAL_FLOOR`, so taking the larger of the two keeps the bound of 1.
#[cfg(any(test, feature = "bench-api"))]
pub fn weight_scale(sigma: f32, dct_profile: &[f32; 8]) -> f32 {
    let g_max = dct_profile.iter().copied().fold(0.0f32, f32::max);
    weight_scale_with_g_max(sigma, g_max)
}

/// [weight_scale] for a profile whose largest gain is `g_max`.
pub fn weight_scale_with_g_max(sigma: f32, g_max: f32) -> f32 {
    let norm = sigma * sigma * g_max * g_max;
    if norm.is_finite() && norm > RECIPROCAL_FLOOR {
        norm
    } else {
        RECIPROCAL_FLOOR
    }
}

/// The zeroth-order modified Bessel function of the first kind, `sum_k ((x / 2)^k / k!)^2`.
///
/// The series converges to `f64` precision well inside 32 terms for every `beta` that
/// [kaiser_window] accepts.
pub(crate) fn bessel_i0(x: f64) -> f64 {
    let half = x / 2.0;
    let mut term = 1.0f64;
    let mut sum = 1.0f64;
    for k in 1..32 {
        term *= half / k as f64;
        sum += term * term;
    }

    sum
}

/// The separable 8-tap Kaiser window `scatter_patch` tapers a patch's contribution with.
///
/// Weighting a patch's edges less than its centre blends the threshold decisions of the many
/// patches covering a pixel, as BM3D's aggregation window does. Pixel `(i, j)` takes
/// `w[i] * w[j]`, with `w[i] = I0(beta * sqrt(1 - (2i / 7 - 1)^2)) / I0(beta)` so the peak is 1.
/// Larger `beta` tapers harder, BM3D uses 2.0, and `beta = 0` returns exactly all ones.
///
/// Every tap is above 0 and at most 1, so the accumulator bounds behind [ACCUM_SCALE] and
/// [cross_frame_accum_scale] still hold. The smallest weight shrinks by `w[0]^2`, `0.193` at
/// `beta = 2`, which leaves the weight floor around 124 units of `wsum` at the default geometry,
/// still above rounding. Only the geometry moves that floor, not match quality.
pub fn kaiser_window(beta: f32) -> [f32; PATCH_SIZE as usize] {
    let denom = bessel_i0(beta as f64);
    let last = (PATCH_SIZE - 1) as f64;
    let mut window = [0.0f32; PATCH_SIZE as usize];
    for (i, tap) in window.iter_mut().enumerate() {
        let position = 2.0 * i as f64 / last - 1.0;
        let radius = (1.0 - position * position).sqrt();
        let numerator = bessel_i0(beta as f64 * radius);
        *tap = (numerator / denom) as f32;
    }

    window
}

/// The magnitude a group weight is clamped to before it enters `wsum`.
///
/// [weight_scale] bounds a normalised weight by 1, a fifth of [ACCUM_CLAMP], and [WEIGHT_GAIN]
/// turns that difference into resolution.
#[cfg(test)]
pub const WEIGHT_CLAMP: f32 = 1.0;

/// The extra fixed-point resolution `wsum` gets over `accum`.
///
/// A weight is bounded by [WEIGHT_CLAMP] and a value by the larger [ACCUM_CLAMP], so counting
/// weights at this multiple spends the same `i32` budget while resolving them this many times
/// finer. A weight can fall to `1/512`, and one below half a unit contributes nothing, so the gain
/// keeps poorly matched groups above that point. `collab_normalise` multiplies it back out.
#[cfg(test)]
pub const WEIGHT_GAIN: f32 = ACCUM_CLAMP / WEIGHT_CLAMP;

/// Low 8 bits of the member buffer's group word hold the member count.
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by collab tests and gpu verifier")
)]
pub const GROUP_SIZE_MASK: u32 = 0xFF;

/// Flag bit in the member buffer's group word indicating a volume grid.
#[cfg_attr(
    not(any(test, feature = "vulkan", feature = "metal")),
    expect(dead_code, reason = "used by collab tests and gpu verifier")
)]
pub const GROUP_USES_GRID: u32 = 0x100;

/// Distance an unfilled match slot holds.
#[cfg(test)]
pub(crate) const UNFILLED_DISTANCE: f32 = 3.0e38;

#[cfg(test)]
pub(crate) const LOCAL_RAISE_LO: f32 = 1.0;

#[cfg(test)]
pub(crate) const LOCAL_RAISE_HI: f32 = 3.0;

/// Host mirror of packing a candidate position and neighbour into one word.
#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) fn pack_pos_t_host(x: u32, y: u32, t: u32) -> u32 {
    (t << 26) | (y << 13) | x
}

/// Host mirror of reading the coordinates out of a packed member word.
#[cfg(any(test, feature = "vulkan", feature = "metal"))]
pub(crate) fn unpack_pos_host(packed: u32) -> (u32, u32) {
    (packed & 0x1FFF, (packed >> 13) & 0x1FFF)
}

/// Host mirror of reading the neighbour field out of a packed member word.
#[cfg(any(test, feature = "vulkan", feature = "metal"))]
pub(crate) fn unpack_t_host(packed: u32) -> u32 {
    packed >> 26
}

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
fn haar_level_host(vals: &mut [f32; 8], start: usize, stride: usize, len: usize, inverse: bool) {
    let half = len / 2;
    let snapshot: Vec<f32> = (0..len).map(|k| vals[start + k * stride]).collect();

    for pair in 0..half {
        if inverse {
            let low = snapshot[pair];
            let high = snapshot[half + pair];
            vals[start + 2 * pair * stride] = (low + high) * std::f32::consts::FRAC_1_SQRT_2;
            vals[start + (2 * pair + 1) * stride] = (low - high) * std::f32::consts::FRAC_1_SQRT_2;
        } else {
            let first = snapshot[2 * pair];
            let second = snapshot[2 * pair + 1];
            vals[start + pair * stride] = (first + second) * std::f32::consts::FRAC_1_SQRT_2;
            vals[start + (half + pair) * stride] = (first - second) * std::f32::consts::FRAC_1_SQRT_2;
        }
    }
}

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
fn haar_levels(len: usize) -> Vec<usize> {
    [4usize, 2].into_iter().filter(|&level| level <= len).collect()
}

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) fn grid_fwd_host(column: &[f32; 8], grid_frames: u32) -> [f32; 8] {
    let frames = grid_frames as usize;
    let volumes = 8 / frames;
    let mut vals = *column;

    for volume in 0..volumes {
        for level in haar_levels(frames) {
            haar_level_host(&mut vals, volume * frames, 1, level, false);
        }
    }

    for frame in 0..frames {
        for level in haar_levels(volumes) {
            haar_level_host(&mut vals, frame, frames, level, false);
        }
    }

    vals
}

#[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
pub(crate) fn grid_inv_host(column: &[f32; 8], grid_frames: u32) -> [f32; 8] {
    let frames = grid_frames as usize;
    let volumes = 8 / frames;
    let mut vals = *column;

    for frame in 0..frames {
        for level in haar_levels(volumes).into_iter().rev() {
            haar_level_host(&mut vals, frame, frames, level, true);
        }
    }

    for volume in 0..volumes {
        for level in haar_levels(frames).into_iter().rev() {
            haar_level_host(&mut vals, volume * frames, 1, level, true);
        }
    }

    vals
}

/// Host model of how `collab_normalise` spreads the patch-weight map, for tests.
#[cfg(test)]
pub(crate) fn spread_weight_map(
    map: &[i32],
    width: u32,
    height: u32,
    kaiser: &[f32; PATCH_SIZE as usize],
) -> Vec<f64> {
    let (width, height) = (width as usize, height as usize);
    let pixels = width * height;
    let patch = PATCH_SIZE as usize;
    let mut spread = vec![0.0f64; map.len()];

    for (out, origins) in spread.chunks_mut(pixels).zip(map.chunks(pixels)) {
        for y in 0..height {
            for x in 0..width {
                let mut total = 0.0f64;
                for row in 0..patch.min(y + 1) {
                    for col in 0..patch.min(x + 1) {
                        let tap = kaiser[row] as f64 * kaiser[col] as f64;
                        total += origins[(y - row) * width + x - col] as f64 * tap;
                    }
                }
                out[y * width + x] = total;
            }
        }
    }

    spread
}

/// [spread_weight_map] rounded to integer per-pixel sums.
#[cfg(test)]
pub(crate) fn expand_weight_map(
    map: &[i32],
    width: u32,
    height: u32,
    kaiser: &[f32; PATCH_SIZE as usize],
) -> Vec<i32> {
    let spread = spread_weight_map(map, width, height, kaiser);
    spread.into_iter().map(|total| total.round() as i32).collect()
}
