#![expect(dead_code, reason = "no kernel uses every helper")]

use spirv_std::arch::{
    atomic_i_add,
    atomic_load,
    atomic_store,
    subgroup_any,
    subgroup_ballot,
    subgroup_ballot_bit_count,
    subgroup_ballot_exclusive_bit_count,
    subgroup_broadcast,
    subgroup_f_add,
    subgroup_f_max,
    subgroup_f_min,
    subgroup_i_add,
    subgroup_inclusive_i_add,
    subgroup_shuffle,
    subgroup_shuffle_down,
    subgroup_shuffle_up,
    subgroup_shuffle_xor,
    subgroup_u_min,
    IndexUnchecked,
};
use spirv_std::glam::UVec4;
use spirv_std::memory::{Scope, Semantics};

/// Repeats `$body` once per index of a literal range, with `$i` bound as a `u32` `const`.
///
/// Every index is a constant, so arrays indexed by `$i` never need a dynamic index. Calls nest.
macro_rules! unroll {
    ($i:ident in $start:literal..$end:literal => $body:block) => {
        ::seq_macro::seq!(UNROLL_INDEX in $start..$end {
            {
                const $i: u32 = UNROLL_INDEX;
                $body
            }
        });
    };
}

pub(crate) use unroll;

/// The semantics of the subgroup barrier, acquire-release on workgroup memory.
const BARRIER_SEMANTICS: u32 = Semantics::WORKGROUP_MEMORY.bits() | Semantics::ACQUIRE_RELEASE.bits();

/// Waits for every thread of the workgroup and makes their shared memory writes visible.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn sync_cube() {
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
}

/// Waits for every thread of the workgroup and makes their storage buffer writes visible.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn sync_cube_storage() {
    spirv_std::arch::device_memory_barrier_with_group_sync();
}

/// Waits for every thread of the subgroup and makes their shared memory writes visible.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn sync_plane() {
    const SUBGROUP: u32 = Scope::Subgroup as u32;
    spirv_std::arch::control_barrier::<SUBGROUP, SUBGROUP, BARRIER_SEMANTICS>();
}

/// Clamps `value` between `low` and `high` with a max then a min.
///
/// A NaN input gives an undefined result.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn clamp_fast(value: f32, low: f32, high: f32) -> f32 {
    let raised = fmax(value, low);
    fmin(raised, high)
}

/// The larger of `a` and `b`, as `GLSL.std.450` `FMax`. A NaN input gives an undefined result.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn fmax(a: f32, b: f32) -> f32 {
    glsl_binary::<GLSL_FMAX>(a, b)
}

/// The smaller of `a` and `b`, as `GLSL.std.450` `FMin`. A NaN input gives an undefined result.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn fmin(a: f32, b: f32) -> f32 {
    glsl_binary::<GLSL_FMIN>(a, b)
}

/// `e` raised to `value`, as `GLSL.std.450` `Exp`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn fexp(value: f32) -> f32 {
    glsl_unary::<GLSL_EXP>(value)
}

/// `2` raised to `value`, as `GLSL.std.450` `Exp2`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn fexp2(value: f32) -> f32 {
    glsl_unary::<GLSL_EXP2>(value)
}

/// The square root of `value`, as `GLSL.std.450` `Sqrt`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn fsqrt(value: f32) -> f32 {
    glsl_unary::<GLSL_SQRT>(value)
}

/// The largest whole number at or below `value`, as `GLSL.std.450` `Floor`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn ffloor(value: f32) -> f32 {
    glsl_unary::<GLSL_FLOOR>(value)
}

/// `value` rounded to the nearest whole number, as `GLSL.std.450` `Round`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn fround(value: f32) -> f32 {
    glsl_unary::<GLSL_ROUND>(value)
}

/// The natural logarithm of `value`, as `GLSL.std.450` `Log`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn flog(value: f32) -> f32 {
    glsl_unary::<GLSL_LOG>(value)
}

/// The base-2 logarithm of `value`, as `GLSL.std.450` `Log2`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn flog2(value: f32) -> f32 {
    glsl_unary::<GLSL_LOG2>(value)
}

/// `base` raised to `exponent`, as `GLSL.std.450` `Pow`.
///
/// A negative `base` gives an undefined result.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn fpow(base: f32, exponent: f32) -> f32 {
    glsl_binary::<GLSL_POW>(base, exponent)
}

/// The sine of `angle` in radians, as `GLSL.std.450` `Sin`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn fsin(angle: f32) -> f32 {
    glsl_unary::<GLSL_SIN>(angle)
}

/// The cosine of `angle` in radians, as `GLSL.std.450` `Cos`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn fcos(angle: f32) -> f32 {
    glsl_unary::<GLSL_COS>(angle)
}

/// The angle of the point `x`, `y` from the positive x axis, as `GLSL.std.450` `Atan2`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn fatan2(y: f32, x: f32) -> f32 {
    glsl_binary::<GLSL_ATAN2>(y, x)
}

/// `GLSL.std.450` instruction number for `Round`.
const GLSL_ROUND: u32 = 1;

/// `GLSL.std.450` instruction number for `Floor`.
const GLSL_FLOOR: u32 = 8;

/// `GLSL.std.450` instruction number for `Sin`.
const GLSL_SIN: u32 = 13;

/// `GLSL.std.450` instruction number for `Cos`.
const GLSL_COS: u32 = 14;

/// `GLSL.std.450` instruction number for `Atan2`.
const GLSL_ATAN2: u32 = 25;

/// `GLSL.std.450` instruction number for `Pow`.
const GLSL_POW: u32 = 26;

/// `GLSL.std.450` instruction number for `Exp`.
const GLSL_EXP: u32 = 27;

/// `GLSL.std.450` instruction number for `Log`.
const GLSL_LOG: u32 = 28;

/// `GLSL.std.450` instruction number for `Exp2`.
const GLSL_EXP2: u32 = 29;

/// `GLSL.std.450` instruction number for `Log2`.
const GLSL_LOG2: u32 = 30;

/// `GLSL.std.450` instruction number for `Sqrt`.
const GLSL_SQRT: u32 = 31;

/// `GLSL.std.450` instruction number for `FMin`.
const GLSL_FMIN: u32 = 37;

/// `GLSL.std.450` instruction number for `FMax`.
const GLSL_FMAX: u32 = 40;

/// `GLSL.std.450` instruction number for `UClamp`.
const GLSL_UCLAMP: u32 = 44;

/// `GLSL.std.450` instruction number for `SClamp`.
const GLSL_SCLAMP: u32 = 45;

/// `GLSL.std.450` instruction number for `Fma`.
const GLSL_FMA: u32 = 50;

/// Runs a one operand `GLSL.std.450` instruction on `f32`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn glsl_unary<const INSTRUCTION: u32>(value: f32) -> f32 {
    let mut result = 0.0_f32;
    // SAFETY: `OpExtInst` on `GLSL.std.450` is a pure scalar `f32` operation reading and writing
    // local stack pointers of matching type.
    unsafe {
        core::arch::asm!(
            "%glsl = OpExtInstImport \"GLSL.std.450\"",
            "%value = OpLoad _ {value}",
            "%result = OpExtInst typeof*{result} %glsl {instruction} %value",
            "OpStore {result} %result",
            value = in(reg) &value,
            result = in(reg) &mut result,
            instruction = const INSTRUCTION,
        );
    }

    result
}

/// Runs a two operand `GLSL.std.450` instruction on `f32`.
///
/// rust-gpu lowers `max` and `min` to a NaN checking body, so this emits the instruction directly.
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn glsl_binary<const INSTRUCTION: u32>(a: f32, b: f32) -> f32 {
    let mut result = 0.0_f32;
    // SAFETY: `OpExtInst` on `GLSL.std.450` is a pure scalar `f32` operation reading and writing
    // local stack pointers of matching type.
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
    // SAFETY: The caller guarantees `value` is finite and within `i32` bounds.
    unsafe { value.to_int_unchecked() }
}

/// Converts to `u32` by truncation. The caller guarantees the value is in range.
#[inline(always)]
pub(crate) fn to_u32_fast(value: f32) -> u32 {
    // SAFETY: The caller guarantees `value` is finite and within `u32` bounds.
    unsafe { value.to_int_unchecked() }
}

/// `a * b + c` as `GLSL.std.450` `Fma`, rounded once.
///
/// The result is marked `NoContraction`, so the driver keeps it as one fused operation.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn ffma(a: f32, b: f32, c: f32) -> f32 {
    glsl_ternary::<f32, GLSL_FMA>(a, b, c)
}

/// `a + b`, never fused with the multiply that feeds either operand.
///
/// The result is marked `NoContraction`, so the driver keeps it as a plain add.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn fadd_unfused(a: f32, b: f32) -> f32 {
    let mut result = 0.0_f32;
    // SAFETY: `OpFAdd` with `NoContraction` is a pure scalar `f32` operation reading and writing
    // local stack pointers of matching type.
    unsafe {
        core::arch::asm!(
            "%a = OpLoad _ {a}",
            "%b = OpLoad _ {b}",
            "%result = OpFAdd typeof*{result} %a %b",
            "OpDecorate %result NoContraction",
            "OpStore {result} %result",
            a = in(reg) &a,
            b = in(reg) &b,
            result = in(reg) &mut result,
        );
    }

    result
}

/// Fused multiply add on `f16`, rounded once.
#[spirv_std::macros::gpu_only]
#[inline(always)]
pub(crate) fn fma_f16(a: f16, b: f16, c: f16) -> f16 {
    glsl_ternary::<f16, GLSL_FMA>(a, b, c)
}

/// Two packed `f16` lanes represented as a native `v2half` vector on SPIR-V.
#[derive(Clone, Copy, Default)]
#[repr(C)]
#[spirv_std::spirv(vector)]
pub struct Half2 {
    lo: f16,
    hi: f16,
}

impl Half2 {
    /// Both `f16` lanes set to positive zero.
    pub(crate) const ZERO: Self = Self {
        lo: 0.0_f16,
        hi: 0.0_f16,
    };
}

/// Reinterprets a 32-bit word as two packed `f16` lanes.
#[cfg(target_arch = "spirv")]
#[inline(always)]
pub(crate) fn half2_from_bits(bits: u32) -> Half2 {
    let mut result = Half2::ZERO;
    // SAFETY: `OpBitcast` reinterprets a 32-bit `u32` into a 32-bit `v2half` (`Half2`) using valid
    // local stack pointers.
    unsafe {
        core::arch::asm!(
            "%bits = OpLoad _ {bits}",
            "%vec = OpBitcast typeof*{result} %bits",
            "OpStore {result} %vec",
            bits = in(reg) &bits,
            result = in(reg) &mut result,
        );
    }

    result
}

/// Reinterprets a 32-bit word as two packed `f16` lanes.
#[cfg(not(target_arch = "spirv"))]
#[inline(always)]
pub(crate) fn half2_from_bits(bits: u32) -> Half2 {
    let lo_bits = bits as u16;
    let hi_bits = (bits >> 16) as u16;
    let lo = f16::from_bits(lo_bits);
    let hi = f16::from_bits(hi_bits);
    Half2 { lo, hi }
}

/// Reinterprets two packed `f16` lanes as a 32-bit word.
#[cfg(target_arch = "spirv")]
#[inline(always)]
pub(crate) fn half2_to_bits(value: Half2) -> u32 {
    let mut bits = 0_u32;
    // SAFETY: `OpBitcast` reinterprets a 32-bit `v2half` (`Half2`) into a 32-bit `u32` using valid
    // local stack pointers.
    unsafe {
        core::arch::asm!(
            "%vec = OpLoad _ {value}",
            "%bits = OpBitcast typeof*{bits} %vec",
            "OpStore {bits} %bits",
            value = in(reg) &value,
            bits = in(reg) &mut bits,
        );
    }

    bits
}

/// Reinterprets two packed `f16` lanes as a 32-bit word.
#[cfg(not(target_arch = "spirv"))]
#[inline(always)]
pub(crate) fn half2_to_bits(value: Half2) -> u32 {
    (value.lo.to_bits() as u32) | ((value.hi.to_bits() as u32) << 16)
}

/// Packs two `f16` values into a `Half2` pair.
#[inline(always)]
pub(crate) fn pack_f16x2(lo: f16, hi: f16) -> Half2 {
    Half2 { lo, hi }
}

/// Unpacks a `Half2` pair into its two `f16` lanes without widening to `f32`.
#[inline(always)]
pub(crate) fn unpack_f16x2(value: Half2) -> (f16, f16) {
    (value.lo, value.hi)
}

/// Subtracts two packed `f16` pairs lane by lane.
#[cfg(target_arch = "spirv")]
#[inline(always)]
pub(crate) fn sub_f16x2(a: Half2, b: Half2) -> Half2 {
    let mut result = Half2::ZERO;
    // SAFETY: `OpFSub` on `Half2` (`v2half`) is a pure vector operation reading and writing local
    // stack pointers of matching type.
    unsafe {
        core::arch::asm!(
            "%a = OpLoad _ {a}",
            "%b = OpLoad _ {b}",
            "%diff = OpFSub typeof*{result} %a %b",
            "OpStore {result} %diff",
            a = in(reg) &a,
            b = in(reg) &b,
            result = in(reg) &mut result,
        );
    }

    result
}

/// Subtracts two packed `f16` pairs lane by lane.
#[cfg(not(target_arch = "spirv"))]
#[inline(always)]
pub(crate) fn sub_f16x2(a: Half2, b: Half2) -> Half2 {
    Half2 {
        lo: a.lo - b.lo,
        hi: a.hi - b.hi,
    }
}

/// Fused multiply add on two packed `f16` lanes, rounded once per lane.
///
/// The result is marked `NoContraction`, so the driver keeps it as one fused operation.
#[cfg(target_arch = "spirv")]
#[inline(always)]
pub(crate) fn fma_f16x2(a: Half2, b: Half2, c: Half2) -> Half2 {
    glsl_ternary::<Half2, GLSL_FMA>(a, b, c)
}

/// Fused multiply add on two packed `f16` lanes, rounded once per lane.
#[cfg(not(target_arch = "spirv"))]
#[inline(always)]
pub(crate) fn fma_f16x2(a: Half2, b: Half2, c: Half2) -> Half2 {
    let lo = (a.lo as f64).mul_add(b.lo as f64, c.lo as f64) as f16;
    let hi = (a.hi as f64).mul_add(b.hi as f64, c.hi as f64) as f16;
    Half2 { lo, hi }
}

/// Widens both `f16` lanes to `f32` and returns their sum.
#[inline(always)]
pub(crate) fn sum_f16x2_to_f32(value: Half2) -> f32 {
    let lo = value.lo as f32;
    let hi = value.hi as f32;
    lo + hi
}

/// Widens both `f16` lanes to `f32` values.
#[inline(always)]
pub(crate) fn half2_to_f32x2(value: Half2) -> (f32, f32) {
    (value.lo as f32, value.hi as f32)
}

/// Runs a three operand `GLSL.std.450` instruction on a float type.
///
/// Its result is marked `NoContraction`, so the driver keeps the instruction whole.
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn glsl_ternary<T: Copy + Default, const INSTRUCTION: u32>(a: T, b: T, c: T) -> T {
    let mut result = T::default();
    // SAFETY: `OpExtInst` on `GLSL.std.450` operates on matching float type `T` via valid local
    // stack pointers and writes only to `result`.
    unsafe {
        core::arch::asm!(
            "%glsl = OpExtInstImport \"GLSL.std.450\"",
            "%a = OpLoad _ {a}",
            "%b = OpLoad _ {b}",
            "%c = OpLoad _ {c}",
            "%result = OpExtInst typeof*{result} %glsl {instruction} %a %b %c",
            "OpDecorate %result NoContraction",
            "OpStore {result} %result",
            a = in(reg) &a,
            b = in(reg) &b,
            c = in(reg) &c,
            result = in(reg) &mut result,
            instruction = const INSTRUCTION,
        );
    }

    result
}

/// Runs a three operand `GLSL.std.450` instruction on an integer type.
#[spirv_std::macros::gpu_only]
#[inline(always)]
fn glsl_ternary_int<T: Copy + Default, const INSTRUCTION: u32>(a: T, b: T, c: T) -> T {
    let mut result = T::default();
    // SAFETY: `OpExtInst` on `GLSL.std.450` operates on matching integer type `T` via valid local
    // stack pointers and writes only to `result`.
    unsafe {
        core::arch::asm!(
            "%glsl = OpExtInstImport \"GLSL.std.450\"",
            "%a = OpLoad _ {a}",
            "%b = OpLoad _ {b}",
            "%c = OpLoad _ {c}",
            "%result = OpExtInst typeof*{result} %glsl {instruction} %a %b %c",
            "OpStore {result} %result",
            a = in(reg) &a,
            b = in(reg) &b,
            c = in(reg) &c,
            result = in(reg) &mut result,
            instruction = const INSTRUCTION,
        );
    }

    result
}

/// Clamps signed `value` between `low` and `high`, as `GLSL.std.450` `SClamp`.
#[cfg(target_arch = "spirv")]
#[inline(always)]
pub(crate) fn sclamp(value: i32, low: i32, high: i32) -> i32 {
    glsl_ternary_int::<i32, GLSL_SCLAMP>(value, low, high)
}

/// Clamps signed `value` between `low` and `high`.
#[cfg(not(target_arch = "spirv"))]
#[inline(always)]
pub(crate) fn sclamp(value: i32, low: i32, high: i32) -> i32 {
    value.clamp(low, high)
}

/// Clamps unsigned `value` between `low` and `high`, as `GLSL.std.450` `UClamp`.
#[cfg(target_arch = "spirv")]
#[inline(always)]
pub(crate) fn uclamp(value: u32, low: u32, high: u32) -> u32 {
    glsl_ternary_int::<u32, GLSL_UCLAMP>(value, low, high)
}

/// Clamps unsigned `value` between `low` and `high`.
#[cfg(not(target_arch = "spirv"))]
#[inline(always)]
pub(crate) fn uclamp(value: u32, low: u32, high: u32) -> u32 {
    value.clamp(low, high)
}

/// Divides `a` by `b` as `OpUDiv` without a zero-divisor check.
///
/// The caller guarantees `b != 0`.
#[cfg(target_arch = "spirv")]
#[inline(always)]
pub(crate) fn udiv_unchecked(a: u32, b: u32) -> u32 {
    let mut result = 0_u32;
    // SAFETY: The caller guarantees `b != 0`, and `OpUDiv` operates on valid local `u32` stack
    // pointers.
    unsafe {
        core::arch::asm!(
            "%a = OpLoad _ {a}",
            "%b = OpLoad _ {b}",
            "%result = OpUDiv typeof*{result} %a %b",
            "OpStore {result} %result",
            a = in(reg) &a,
            b = in(reg) &b,
            result = in(reg) &mut result,
        );
    }

    result
}

/// Divides `a` by `b` without a zero-divisor check.
///
/// The caller guarantees `b != 0`.
#[cfg(not(target_arch = "spirv"))]
#[inline(always)]
pub(crate) fn udiv_unchecked(a: u32, b: u32) -> u32 {
    a / b
}

/// Computes `a % b` as `OpUMod` without a zero-divisor check.
///
/// The caller guarantees `b != 0`.
#[cfg(target_arch = "spirv")]
#[inline(always)]
pub(crate) fn urem_unchecked(a: u32, b: u32) -> u32 {
    let mut result = 0_u32;
    // SAFETY: The caller guarantees `b != 0`, and `OpUMod` operates on valid local `u32` stack
    // pointers.
    unsafe {
        core::arch::asm!(
            "%a = OpLoad _ {a}",
            "%b = OpLoad _ {b}",
            "%result = OpUMod typeof*{result} %a %b",
            "OpStore {result} %result",
            a = in(reg) &a,
            b = in(reg) &b,
            result = in(reg) &mut result,
        );
    }

    result
}

/// Computes `a % b` without a zero-divisor check.
///
/// The caller guarantees `b != 0`.
#[cfg(not(target_arch = "spirv"))]
#[inline(always)]
pub(crate) fn urem_unchecked(a: u32, b: u32) -> u32 {
    a % b
}

/// Adds to `target` at device scope with relaxed ordering and returns the old value.
#[inline(always)]
pub(crate) fn atomic_add_relaxed_i32(target: &mut i32, value: i32) -> i32 {
    // SAFETY: `target` is a valid, aligned storage-buffer element for device-scope atomic access.
    unsafe { atomic_i_add::<i32, { Scope::Device as u32 }, 0>(target, value) }
}

/// Adds to `target` at device scope with relaxed ordering and returns the old value.
#[inline(always)]
pub(crate) fn atomic_add_relaxed_u32(target: &mut u32, value: u32) -> u32 {
    // SAFETY: `target` is a valid, aligned storage-buffer element for device-scope atomic access.
    unsafe { atomic_i_add::<u32, { Scope::Device as u32 }, 0>(target, value) }
}

/// The semantics of a workgroup atomic load, acquire on workgroup memory as CubeCL emits it.
const WORKGROUP_LOAD_SEMANTICS: u32 = Semantics::WORKGROUP_MEMORY.bits() | Semantics::ACQUIRE.bits();

/// The semantics of a workgroup atomic store, release on workgroup memory as CubeCL emits it.
const WORKGROUP_STORE_SEMANTICS: u32 = Semantics::WORKGROUP_MEMORY.bits() | Semantics::RELEASE.bits();

/// The semantics of a workgroup atomic add, acquire-release on workgroup memory as CubeCL emits it.
const WORKGROUP_ADD_SEMANTICS: u32 = Semantics::WORKGROUP_MEMORY.bits() | Semantics::ACQUIRE_RELEASE.bits();

/// Reads the shared `target` atomically at workgroup scope.
#[inline(always)]
pub(crate) fn workgroup_atomic_load_u32(target: &u32) -> u32 {
    // SAFETY: `target` is a valid, aligned workgroup-memory element for workgroup-scope atomics.
    unsafe { atomic_load::<u32, { Scope::Workgroup as u32 }, WORKGROUP_LOAD_SEMANTICS>(target) }
}

/// Writes `value` to the shared `target` atomically at workgroup scope.
#[inline(always)]
pub(crate) fn workgroup_atomic_store_u32(target: &mut u32, value: u32) {
    // SAFETY: `target` is a valid, aligned workgroup-memory element for workgroup-scope atomics.
    unsafe { atomic_store::<u32, { Scope::Workgroup as u32 }, WORKGROUP_STORE_SEMANTICS>(target, value) }
}

/// Adds `value` to the shared `target` atomically at workgroup scope and returns the old value.
#[inline(always)]
pub(crate) fn workgroup_atomic_add_u32(target: &mut u32, value: u32) -> u32 {
    // SAFETY: `target` is a valid, aligned workgroup-memory element for workgroup-scope atomics.
    unsafe { atomic_i_add::<u32, { Scope::Workgroup as u32 }, WORKGROUP_ADD_SEMANTICS>(target, value) }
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
            // SAFETY: The caller guarantees `lane` is uniform across active subgroup invocations
            // and within the active subgroup size.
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

/// Reads `value` from the lane `delta` above the own lane.
///
/// A lane whose source lane is past the subgroup or inactive reads an undefined value.
#[inline(always)]
pub(crate) fn plane_shuffle_down_f32(value: f32, delta: u32) -> f32 {
    subgroup_shuffle_down(value, delta)
}

/// Whether `vote` is true on any active lane of the subgroup.
///
/// Every lane of the workgroup must reach the call, or the lanes that left take no part in the vote.
#[inline(always)]
pub(crate) fn plane_any(vote: bool) -> bool {
    subgroup_any(vote)
}

/// Sums `value` across the subgroup.
#[inline(always)]
pub(crate) fn plane_sum(value: f32) -> f32 {
    subgroup_f_add(value)
}

/// Sums `value` across the subgroup.
#[inline(always)]
pub(crate) fn plane_sum_u32(value: u32) -> u32 {
    subgroup_i_add(value)
}

/// The lowest `value` across the subgroup.
#[inline(always)]
pub(crate) fn plane_min_f32(value: f32) -> f32 {
    subgroup_f_min(value)
}

/// The lowest `value` across the subgroup.
#[inline(always)]
pub(crate) fn plane_min_u32(value: u32) -> u32 {
    subgroup_u_min(value)
}

/// The highest `value` across the subgroup.
#[inline(always)]
pub(crate) fn plane_max(value: f32) -> f32 {
    subgroup_f_max(value)
}

/// The inclusive prefix sum of `value` across the subgroup.
#[inline(always)]
pub(crate) fn plane_inclusive_add(value: u32) -> u32 {
    subgroup_inclusive_i_add(value)
}

/// Collects `predicate` across active lanes of the subgroup into a 128-bit lane mask.
#[inline(always)]
pub(crate) fn plane_ballot(predicate: bool) -> UVec4 {
    subgroup_ballot(predicate)
}

/// Counts set bits in `mask` for active lanes below the own lane.
#[inline(always)]
pub(crate) fn plane_ballot_exclusive_count(mask: UVec4) -> u32 {
    subgroup_ballot_exclusive_bit_count(mask)
}

/// Counts set bits in `mask` across the subgroup.
#[inline(always)]
pub(crate) fn plane_ballot_count(mask: UVec4) -> u32 {
    subgroup_ballot_bit_count(mask)
}

/// Counts the set bits in `value`, as SPIR-V `OpBitCount`.
#[cfg(target_arch = "spirv")]
#[inline(always)]
pub(crate) fn bit_count(value: u32) -> u32 {
    let mut result = 0_u32;
    // SAFETY: `OpBitCount` is a pure scalar SPIR-V instruction on `u32` with valid stack pointers.
    unsafe {
        core::arch::asm!(
            "%value = OpLoad _ {value}",
            "%result = OpBitCount typeof*{result} %value",
            "OpStore {result} %result",
            value = in(reg) &value,
            result = in(reg) &mut result,
        );
    }

    result
}

/// Counts the set bits in `value`.
#[cfg(not(target_arch = "spirv"))]
#[inline(always)]
pub(crate) fn bit_count(value: u32) -> u32 {
    value.count_ones()
}

/// Reads `slice[index]` from a slice or an array without a bounds check.
///
/// The caller guarantees `index` is in range.
#[inline(always)]
pub(crate) fn read_unchecked<T: Copy, S: IndexUnchecked<T> + ?Sized>(slice: &S, index: u32) -> T {
    // SAFETY: The caller guarantees `index` is within `slice`'s bounds.
    unsafe { *slice.index_unchecked(index as usize) }
}

/// Writes `slice[index]` in a slice or an array without a bounds check.
///
/// The caller guarantees `index` is in range.
#[inline(always)]
pub(crate) fn write_unchecked<T, S: IndexUnchecked<T> + ?Sized>(slice: &mut S, index: u32, value: T) {
    // SAFETY: The caller guarantees `index` is within `slice`'s bounds and has exclusive access.
    unsafe {
        *slice.index_unchecked_mut(index as usize) = value;
    }
}

#[cfg(target_arch = "spirv")]
#[inline(always)]
fn sort_fmin(a: f32, b: f32) -> f32 {
    fmin(a, b)
}

#[cfg(not(target_arch = "spirv"))]
#[inline(always)]
fn sort_fmin(a: f32, b: f32) -> f32 {
    a.min(b)
}

#[cfg(target_arch = "spirv")]
#[inline(always)]
fn sort_fmax(a: f32, b: f32) -> f32 {
    fmax(a, b)
}

#[cfg(not(target_arch = "spirv"))]
#[inline(always)]
fn sort_fmax(a: f32, b: f32) -> f32 {
    a.max(b)
}

#[inline(always)]
fn cas_f32(a: &mut f32, b: &mut f32) {
    let lo = sort_fmin(*a, *b);
    let hi = sort_fmax(*a, *b);
    *a = lo;
    *b = hi;
}

/// Branchless 19-comparator median of 9 `f32` values (zero dynamic indexing).
#[inline(always)]
pub(crate) fn median9_f32(vals: [f32; 9]) -> f32 {
    let [mut v0, mut v1, mut v2, mut v3, mut v4, mut v5, mut v6, mut v7, mut v8] = vals;

    cas_f32(&mut v0, &mut v1);
    cas_f32(&mut v1, &mut v2);
    cas_f32(&mut v0, &mut v1);

    cas_f32(&mut v3, &mut v4);
    cas_f32(&mut v4, &mut v5);
    cas_f32(&mut v3, &mut v4);

    cas_f32(&mut v6, &mut v7);
    cas_f32(&mut v7, &mut v8);
    cas_f32(&mut v6, &mut v7);

    let max_of_mins = sort_fmax(sort_fmax(v0, v3), v6);
    let min_of_maxes = sort_fmin(sort_fmin(v2, v5), v8);

    cas_f32(&mut v1, &mut v4);
    cas_f32(&mut v4, &mut v7);
    cas_f32(&mut v1, &mut v4);

    let mut a = max_of_mins;
    let mut b = v4;
    let mut c = min_of_maxes;
    cas_f32(&mut a, &mut b);
    cas_f32(&mut b, &mut c);
    cas_f32(&mut a, &mut b);

    b
}

/// Branchless 25-comparator full sorting network for 9 `f32` values (zero dynamic indexing).
#[inline(always)]
pub(crate) fn sort9_f32(vals: [f32; 9]) -> [f32; 9] {
    let [mut v0, mut v1, mut v2, mut v3, mut v4, mut v5, mut v6, mut v7, mut v8] = vals;

    cas_f32(&mut v0, &mut v1);
    cas_f32(&mut v3, &mut v4);
    cas_f32(&mut v6, &mut v7);

    cas_f32(&mut v1, &mut v2);
    cas_f32(&mut v4, &mut v5);
    cas_f32(&mut v7, &mut v8);

    cas_f32(&mut v0, &mut v1);
    cas_f32(&mut v3, &mut v4);
    cas_f32(&mut v6, &mut v7);
    cas_f32(&mut v2, &mut v5);

    cas_f32(&mut v0, &mut v3);
    cas_f32(&mut v1, &mut v4);
    cas_f32(&mut v5, &mut v8);

    cas_f32(&mut v3, &mut v6);
    cas_f32(&mut v4, &mut v7);
    cas_f32(&mut v2, &mut v5);

    cas_f32(&mut v0, &mut v3);
    cas_f32(&mut v1, &mut v4);
    cas_f32(&mut v5, &mut v7);
    cas_f32(&mut v2, &mut v6);

    cas_f32(&mut v1, &mut v3);
    cas_f32(&mut v4, &mut v6);
    cas_f32(&mut v2, &mut v4);
    cas_f32(&mut v5, &mut v6);

    cas_f32(&mut v2, &mut v3);

    [v0, v1, v2, v3, v4, v5, v6, v7, v8]
}

#[inline(always)]
fn cas_i32(a: &mut i32, b: &mut i32) {
    let lo = (*a).min(*b);
    let hi = (*a).max(*b);
    *a = lo;
    *b = hi;
}

/// Branchless 19-comparator median of 9 `i32` values (zero dynamic indexing).
#[inline(always)]
pub(crate) fn median9_i32(vals: [i32; 9]) -> i32 {
    let [mut v0, mut v1, mut v2, mut v3, mut v4, mut v5, mut v6, mut v7, mut v8] = vals;

    cas_i32(&mut v0, &mut v1);
    cas_i32(&mut v1, &mut v2);
    cas_i32(&mut v0, &mut v1);

    cas_i32(&mut v3, &mut v4);
    cas_i32(&mut v4, &mut v5);
    cas_i32(&mut v3, &mut v4);

    cas_i32(&mut v6, &mut v7);
    cas_i32(&mut v7, &mut v8);
    cas_i32(&mut v6, &mut v7);

    let max_of_mins = v0.max(v3).max(v6);
    let min_of_maxes = v2.min(v5).min(v8);

    cas_i32(&mut v1, &mut v4);
    cas_i32(&mut v4, &mut v7);
    cas_i32(&mut v1, &mut v4);

    let mut a = max_of_mins;
    let mut b = v4;
    let mut c = min_of_maxes;
    cas_i32(&mut a, &mut b);
    cas_i32(&mut b, &mut c);
    cas_i32(&mut a, &mut b);

    b
}

/// Branchless 25-comparator full sorting network for 9 `i32` values (zero dynamic indexing).
#[inline(always)]
pub(crate) fn sort9_i32(vals: [i32; 9]) -> [i32; 9] {
    let [mut v0, mut v1, mut v2, mut v3, mut v4, mut v5, mut v6, mut v7, mut v8] = vals;

    cas_i32(&mut v0, &mut v1);
    cas_i32(&mut v3, &mut v4);
    cas_i32(&mut v6, &mut v7);

    cas_i32(&mut v1, &mut v2);
    cas_i32(&mut v4, &mut v5);
    cas_i32(&mut v7, &mut v8);

    cas_i32(&mut v0, &mut v1);
    cas_i32(&mut v3, &mut v4);
    cas_i32(&mut v6, &mut v7);
    cas_i32(&mut v2, &mut v5);

    cas_i32(&mut v0, &mut v3);
    cas_i32(&mut v1, &mut v4);
    cas_i32(&mut v5, &mut v8);

    cas_i32(&mut v3, &mut v6);
    cas_i32(&mut v4, &mut v7);
    cas_i32(&mut v2, &mut v5);

    cas_i32(&mut v0, &mut v3);
    cas_i32(&mut v1, &mut v4);
    cas_i32(&mut v5, &mut v7);
    cas_i32(&mut v2, &mut v6);

    cas_i32(&mut v1, &mut v3);
    cas_i32(&mut v4, &mut v6);
    cas_i32(&mut v2, &mut v4);
    cas_i32(&mut v5, &mut v6);

    cas_i32(&mut v2, &mut v3);

    [v0, v1, v2, v3, v4, v5, v6, v7, v8]
}

#[cfg(test)]
mod tests {
    use super::{median9_f32, median9_i32, sort9_f32, sort9_i32};

    #[test]
    fn median9_and_sort9_pass_zero_one_principle_and_edge_cases() {
        // Zero-One Principle: correctness on all 2^9 = 512 binary inputs proves correctness on all inputs.
        for mask in 0_u32..512 {
            let mut input_f32 = [0.0_f32; 9];
            let mut input_i32 = [0_i32; 9];
            for bit in 0..9 {
                let is_one = ((mask >> bit) & 1) != 0;
                input_f32[bit] = if is_one { 1.0 } else { 0.0 };
                input_i32[bit] = i32::from(is_one);
            }

            let mut expected_f32 = input_f32;
            expected_f32.sort_by(f32::total_cmp);
            assert_eq!(sort9_f32(input_f32), expected_f32, "sort9_f32 failed on mask {mask:#011b}");
            assert_eq!(
                median9_f32(input_f32),
                expected_f32[4],
                "median9_f32 failed on mask {mask:#011b}"
            );

            let mut expected_i32 = input_i32;
            expected_i32.sort();
            assert_eq!(sort9_i32(input_i32), expected_i32, "sort9_i32 failed on mask {mask:#011b}");
            assert_eq!(
                median9_i32(input_i32),
                expected_i32[4],
                "median9_i32 failed on mask {mask:#011b}"
            );
        }

        let cases_f32: [[f32; 9]; 4] = [
            [9.0, 1.0, 8.0, 2.0, 7.0, 3.0, 6.0, 4.0, 5.0],
            [-3.5, -3.5, 0.0, 2.25, -100.0, 100.0, 2.25, 0.0, -0.1],
            [f32::NEG_INFINITY, f32::INFINITY, 0.0, -1.0, 1.0, f32::MAX, f32::MIN, 0.5, -0.5],
            [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
        ];
        for case in cases_f32 {
            let mut expected = case;
            expected.sort_by(f32::total_cmp);
            assert_eq!(sort9_f32(case), expected);
            assert_eq!(median9_f32(case), expected[4]);
        }

        let cases_i32: [[i32; 9]; 3] = [
            [9, 1, 8, 2, 7, 3, 6, 4, 5],
            [i32::MIN, i32::MAX, 0, -1, 1, -42, 42, -1, i32::MAX],
            [7, 7, 7, 7, 7, 7, 7, 7, 7],
        ];
        for case in cases_i32 {
            let mut expected = case;
            expected.sort();
            assert_eq!(sort9_i32(case), expected);
            assert_eq!(median9_i32(case), expected[4]);
        }
    }
}
