#![expect(
    dead_code,
    unused_macros,
    unused_imports,
    reason = "no kernel uses every helper"
)]

use spirv_std::arch::{
    IndexUnchecked,
    atomic_i_add,
    subgroup_broadcast,
    subgroup_f_add,
    subgroup_shuffle,
    subgroup_shuffle_up,
    subgroup_shuffle_xor,
};
use spirv_std::memory::Scope;

/// Repeats `$body` once per index with `$i` bound as a `const`, so every array index is constant.
macro_rules! unroll {
    ($i:ident in 0..2 => $body:block) => { unroll!(@ $i [0 1] $body) };
    ($i:ident in 0..3 => $body:block) => { unroll!(@ $i [0 1 2] $body) };
    ($i:ident in 0..4 => $body:block) => { unroll!(@ $i [0 1 2 3] $body) };
    ($i:ident in 0..8 => $body:block) => { unroll!(@ $i [0 1 2 3 4 5 6 7] $body) };
    (@ $i:ident [$($n:literal)*] $body:block) => { $( { const $i: u32 = $n; $body } )* };
}

pub(crate) use unroll;

/// Clamps `value` between `low` and `high` with a max then a min.
///
/// A NaN input gives an undefined result.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn clamp_fast(value: f32, low: f32, high: f32) -> f32 {
    let raised = glsl_binary::<GLSL_FMAX>(value, low);
    glsl_binary::<GLSL_FMIN>(raised, high)
}

/// `GLSL.std.450` instruction number for `FMin`.
const GLSL_FMIN: u32 = 37;

/// `GLSL.std.450` instruction number for `FMax`.
const GLSL_FMAX: u32 = 40;

/// Runs a two operand `GLSL.std.450` instruction on `f32`.
///
/// rust-gpu lowers `max` and `min` to a NaN checking body, so this emits the instruction directly.
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn glsl_binary<const INSTRUCTION: u32>(a: f32, b: f32) -> f32 {
    let mut result = 0.0_f32;
    unsafe {
        core::arch::asm!(
            "%glsl = OpExtInstImport \"GLSL.std.450\"",
            "%a = OpLoad _ {a}",
            "%b = OpLoad _ {b}",
            "%result = OpExtInst typeof*{result} %glsl {instruction} %a %b",
            "OpStore {result} %result",
            a = in(reg) &a,
            b = in(reg) &b,
            result = in(reg) &mut result,
            instruction = const INSTRUCTION,
        );
    }
    result
}

/// Converts to `i32` by truncation. The caller guarantees the value is in range.
#[inline(always)]
pub(crate) fn to_i32_fast(value: f32) -> i32 {
    unsafe { value.to_int_unchecked() }
}

/// Converts to `u32` by truncation. The caller guarantees the value is in range.
#[inline(always)]
pub(crate) fn to_u32_fast(value: f32) -> u32 {
    unsafe { value.to_int_unchecked() }
}

/// Fused multiply add on `f16`, rounded once.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn fma_f16(a: f16, b: f16, c: f16) -> f16 {
    let mut result = f16::default();
    unsafe {
        core::arch::asm!(
            "%glsl = OpExtInstImport \"GLSL.std.450\"",
            "%a = OpLoad _ {a}",
            "%b = OpLoad _ {b}",
            "%c = OpLoad _ {c}",
            "%result = OpExtInst typeof*{result} %glsl 50 %a %b %c",
            "OpStore {result} %result",
            a = in(reg) &a,
            b = in(reg) &b,
            c = in(reg) &c,
            result = in(reg) &mut result,
        );
    }
    result
}

/// Adds to `target` at device scope with relaxed ordering and returns the old value.
#[inline(always)]
pub(crate) fn atomic_add_relaxed_i32(target: &mut i32, value: i32) -> i32 {
    unsafe { atomic_i_add::<i32, { Scope::Device as u32 }, 0>(target, value) }
}

/// Adds to `target` at device scope with relaxed ordering and returns the old value.
#[inline(always)]
pub(crate) fn atomic_add_relaxed_u32(target: &mut u32, value: u32) -> u32 {
    unsafe { atomic_i_add::<u32, { Scope::Device as u32 }, 0>(target, value) }
}

/// Defines the subgroup helpers for one scalar type.
macro_rules! plane_ops {
    ($ty:ty, $shuffle:ident, $shuffle_xor:ident, $shuffle_up:ident, $broadcast:ident) => {
        /// Reads `value` from the given lane of the subgroup.
        #[inline(always)]
        pub(crate) fn $shuffle(value: $ty, lane: u32) -> $ty {
            subgroup_shuffle(value, lane)
        }

        /// Reads `value` from the lane found by xor-ing the own lane with `mask`.
        #[inline(always)]
        pub(crate) fn $shuffle_xor(value: $ty, mask: u32) -> $ty {
            subgroup_shuffle_xor(value, mask)
        }

        /// Reads `value` from the lane `delta` below the own lane.
        #[inline(always)]
        pub(crate) fn $shuffle_up(value: $ty, delta: u32) -> $ty {
            subgroup_shuffle_up(value, delta)
        }

        /// Reads `value` from the given lane, which must be a constant across the subgroup.
        #[inline(always)]
        pub(crate) fn $broadcast(value: $ty, lane: u32) -> $ty {
            unsafe { subgroup_broadcast(value, lane) }
        }
    };
}

plane_ops!(
    f32,
    plane_shuffle,
    plane_shuffle_xor,
    plane_shuffle_up,
    plane_broadcast
);
plane_ops!(
    u32,
    plane_shuffle_u32,
    plane_shuffle_xor_u32,
    plane_shuffle_up_u32,
    plane_broadcast_u32
);

/// Sums `value` across the subgroup.
#[inline(always)]
pub(crate) fn plane_sum(value: f32) -> f32 {
    subgroup_f_add(value)
}

/// Reads `slice[index]` without a bounds check. The caller guarantees `index` is in range.
#[inline(always)]
pub(crate) fn read_unchecked<T: Copy>(slice: &[T], index: u32) -> T {
    unsafe { *slice.index_unchecked(index as usize) }
}

/// Writes `slice[index]` without a bounds check. The caller guarantees `index` is in range.
#[inline(always)]
pub(crate) fn write_unchecked<T>(slice: &mut [T], index: u32, value: T) {
    unsafe {
        *slice.index_unchecked_mut(index as usize) = value;
    }
}
