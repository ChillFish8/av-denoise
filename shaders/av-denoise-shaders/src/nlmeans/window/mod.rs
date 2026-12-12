mod fill;
#[cfg(feature = "nlmeans-window-pair")]
pub mod pair;
pub mod single;
mod sums;

/// Emits one window entry per channel count, workgroup shape and size bucket.
///
/// The first argument is the kernel body and the bindings its entries take after the spec
/// constants. Every entry gets the workgroup and local ids, `params` as its push constants, the
/// spec constants `width`, `height`, `patch_radius` and `search_radius`, and three workgroup
/// arrays sized for its bucket. Entries are named `<kernel>_c<ch>_<shape>_<bucket>`, such as
/// `nlm_window_single_c2_s32x16_p8r16`.
macro_rules! window_entries {
    ($kernel:ident $params:ty, $bindings:tt) => {
        $crate::nlmeans::window::window_entries!(@shapes $kernel $params, $bindings, 1);
        $crate::nlmeans::window::window_entries!(@shapes $kernel $params, $bindings, 2);
    };
    (@shapes $kernel:ident $params:ty, $bindings:tt, $ch:literal) => {
        $crate::nlmeans::window::window_entries!(
            @buckets $kernel $params, $bindings, $ch, b32x8, 32, 8, false
        );
        $crate::nlmeans::window::window_entries!(
            @buckets $kernel $params, $bindings, $ch, b32x16, 32, 16, false
        );
        $crate::nlmeans::window::window_entries!(
            @buckets $kernel $params, $bindings, $ch, s32x8, 32, 8, true
        );
        $crate::nlmeans::window::window_entries!(
            @buckets $kernel $params, $bindings, $ch, s32x16, 32, 16, true
        );
        $crate::nlmeans::window::window_entries!(
            @buckets $kernel $params, $bindings, $ch, s16x16, 16, 16, true
        );
    };
    (
        @buckets $kernel:ident $params:ty, $bindings:tt, $ch:literal, $shape:ident, $bx:literal,
        $by:literal, $separable:literal
    ) => {
        $crate::nlmeans::window::window_entries!(
            @entry $kernel $params, $bindings, $ch, $shape, $bx, $by, $separable, p4r6, 4, 6
        );
        $crate::nlmeans::window::window_entries!(
            @entry $kernel $params, $bindings, $ch, $shape, $bx, $by, $separable, p4r8, 4, 8
        );
        $crate::nlmeans::window::window_entries!(
            @entry $kernel $params, $bindings, $ch, $shape, $bx, $by, $separable, p6r10, 6, 10
        );
        $crate::nlmeans::window::window_entries!(
            @entry $kernel $params, $bindings, $ch, $shape, $bx, $by, $separable, p8r12, 8, 12
        );
        $crate::nlmeans::window::window_entries!(
            @entry $kernel $params, $bindings, $ch, $shape, $bx, $by, $separable, p8r16, 8, 16
        );
    };
    (
        @entry $kernel:ident $params:ty, ($($binding:tt)*), $ch:literal, $shape:ident, $bx:literal,
        $by:literal, $separable:literal, $bucket:ident, $max_p:literal, $max_r:literal
    ) => {
        $crate::sized::sized_entries!(
            #[expect(
                clippy::too_many_arguments,
                reason = "every argument is a binding, a builtin, a spec constant or a shared array"
            )]
            $kernel(
                #[spirv(workgroup_id)] group: ::spirv_std::glam::UVec3,
                #[spirv(local_invocation_id)] local: ::spirv_std::glam::UVec3,
                #[spirv(push_constant)] params: &$params,
                #[spirv(spec_constant(id = 0))] width: u32,
                #[spirv(spec_constant(id = 1))] height: u32,
                #[spirv(spec_constant(id = 2))] patch_radius: u32,
                #[spirv(spec_constant(id = 3))] search_radius: u32,
                $($binding)*
                #[spirv(workgroup)] smem_center: &mut [
                    f32;
                    $crate::nlmeans::helpers::expanded_tile_words($bx, $by, $max_r, $ch) as usize
                ],
                #[spirv(workgroup)] smem_dist: &mut [
                    f32;
                    $crate::nlmeans::helpers::distance_tile_words($bx, $by, $max_p) as usize
                ],
                #[spirv(workgroup)] row_sums: &mut [
                    f32;
                    $crate::nlmeans::helpers::row_sum_words($separable, $bx, $by, $max_p) as usize
                ],
            ),
            [(
                ${concat(c, $ch, _, $shape, _, $bucket)},
                ($bx, $by),
                $ch,
                $bx,
                $by,
                $separable,
                $max_p,
                $max_r,
                { $crate::nlmeans::helpers::expanded_tile_words($bx, $by, $max_r, $ch) as usize },
                { $crate::nlmeans::helpers::distance_tile_words($bx, $by, $max_p) as usize },
                { $crate::nlmeans::helpers::row_sum_words($separable, $bx, $by, $max_p) as usize }
            )],
        );
    };
}

pub(crate) use window_entries;

/// Emits one pair window entry per channel count, workgroup shape and size bucket.
///
/// Every entry gets the workgroup and local ids, `params` as its push constants, the spec
/// constants `width`, `height`, `patch_radius`, `search_radius`, `use_confidence`, `step`,
/// `blocks_x` and `blocks_y`, and five workgroup arrays sized for its bucket.
macro_rules! window_pair_entries {
    ($kernel:ident $params:ty, $bindings:tt) => {
        $crate::nlmeans::window::window_pair_entries!(@shapes $kernel $params, $bindings, 1);
        $crate::nlmeans::window::window_pair_entries!(@shapes $kernel $params, $bindings, 2);
    };
    (@shapes $kernel:ident $params:ty, $bindings:tt, $ch:literal) => {
        $crate::nlmeans::window::window_pair_entries!(
            @buckets $kernel $params, $bindings, $ch, b32x8, 32, 8, false
        );
        $crate::nlmeans::window::window_pair_entries!(
            @buckets $kernel $params, $bindings, $ch, b32x16, 32, 16, false
        );
        $crate::nlmeans::window::window_pair_entries!(
            @buckets $kernel $params, $bindings, $ch, s32x8, 32, 8, true
        );
        $crate::nlmeans::window::window_pair_entries!(
            @buckets $kernel $params, $bindings, $ch, s32x16, 32, 16, true
        );
        $crate::nlmeans::window::window_pair_entries!(
            @buckets $kernel $params, $bindings, $ch, s16x16, 16, 16, true
        );
    };
    (
        @buckets $kernel:ident $params:ty, $bindings:tt, $ch:literal, $shape:ident, $bx:literal,
        $by:literal, $separable:literal
    ) => {
        $crate::nlmeans::window::window_pair_entries!(
            @entry $kernel $params, $bindings, $ch, $shape, $bx, $by, $separable, p4r6, 4, 6
        );
        $crate::nlmeans::window::window_pair_entries!(
            @entry $kernel $params, $bindings, $ch, $shape, $bx, $by, $separable, p4r8, 4, 8
        );
        $crate::nlmeans::window::window_pair_entries!(
            @entry $kernel $params, $bindings, $ch, $shape, $bx, $by, $separable, p6r10, 6, 10
        );
        $crate::nlmeans::window::window_pair_entries!(
            @entry $kernel $params, $bindings, $ch, $shape, $bx, $by, $separable, p8r12, 8, 12
        );
        $crate::nlmeans::window::window_pair_entries!(
            @entry $kernel $params, $bindings, $ch, $shape, $bx, $by, $separable, p8r16, 8, 16
        );
    };
    (
        @entry $kernel:ident $params:ty, ($($binding:tt)*), $ch:literal, $shape:ident, $bx:literal,
        $by:literal, $separable:literal, $bucket:ident, $max_p:literal, $max_r:literal
    ) => {
        $crate::sized::sized_entries!(
            #[expect(
                clippy::too_many_arguments,
                reason = "every argument is a binding, a builtin, a spec constant or a shared array"
            )]
            $kernel(
                #[spirv(workgroup_id)] group: ::spirv_std::glam::UVec3,
                #[spirv(local_invocation_id)] local: ::spirv_std::glam::UVec3,
                #[spirv(push_constant)] params: &$params,
                #[spirv(spec_constant(id = 0))] width: u32,
                #[spirv(spec_constant(id = 1))] height: u32,
                #[spirv(spec_constant(id = 2))] patch_radius: u32,
                #[spirv(spec_constant(id = 3))] search_radius: u32,
                #[spirv(spec_constant(id = 4))] use_confidence: u32,
                #[spirv(spec_constant(id = 5))] step: u32,
                #[spirv(spec_constant(id = 6))] blocks_x: u32,
                #[spirv(spec_constant(id = 7))] blocks_y: u32,
                $($binding)*
                #[spirv(workgroup)] smem_center: &mut [
                    f32;
                    $crate::nlmeans::helpers::expanded_tile_words($bx, $by, $max_p, $ch) as usize
                ],
                #[spirv(workgroup)] smem_fwd: &mut [
                    f32;
                    $crate::nlmeans::helpers::distance_tile_words($bx, $by, $max_p) as usize
                ],
                #[spirv(workgroup)] smem_bwd: &mut [
                    f32;
                    $crate::nlmeans::helpers::distance_tile_words($bx, $by, $max_p) as usize
                ],
                #[spirv(workgroup)] row_sums_fwd: &mut [
                    f32;
                    $crate::nlmeans::helpers::row_sum_words($separable, $bx, $by, $max_p) as usize
                ],
                #[spirv(workgroup)] row_sums_bwd: &mut [
                    f32;
                    $crate::nlmeans::helpers::row_sum_words($separable, $bx, $by, $max_p) as usize
                ],
            ),
            [(
                ${concat(c, $ch, _, $shape, _, $bucket)},
                ($bx, $by),
                $ch,
                $bx,
                $by,
                $separable,
                $max_p,
                $max_r,
                { $crate::nlmeans::helpers::expanded_tile_words($bx, $by, $max_p, $ch) as usize },
                { $crate::nlmeans::helpers::distance_tile_words($bx, $by, $max_p) as usize },
                { $crate::nlmeans::helpers::row_sum_words($separable, $bx, $by, $max_p) as usize }
            )],
        );
    };
}

pub(crate) use window_pair_entries;
