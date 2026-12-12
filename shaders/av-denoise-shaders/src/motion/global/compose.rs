use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::Similarity;
use crate::helpers::{ffma, read_unchecked, write_unchecked};
use crate::motion::{AFFINE_WORDS, MODEL_WORDS};

/// A gap-table entry with no pair model, which composes as no motion.
const NO_PAIR: u32 = u32::MAX;

/// The model word that is non-zero when the model holds motion.
const VALID_WORD: u32 = 4;

/// Push constants for [mc_compose_models].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ComposeParams {
    /// The neighbours to compose, one per thread.
    pub neighbours: u32,
    /// The neighbours behind the centre, which come first.
    pub past_neighbours: u32,
}

/// Composes the camera model from the centre frame to each neighbour, in luma pixels.
///
/// One thread handles one neighbour, in motion-field order with the first `past_neighbours`
/// behind the centre. Its `max_steps` gap entries name the model-ring slots between the centre
/// and that neighbour, listed from the centre outward. A future neighbour applies them in order.
/// A past neighbour multiplies them into the motion from the neighbour to the centre and writes
/// its inverse. A [NO_PAIR] entry, or a model whose `valid` word is zero, counts as no motion.
///
/// Each output is `m00, m01, m10, m11, tx, ty`. `max_steps` is at least 1, and threads past
/// `neighbours` write nothing.
#[spirv(compute(threads(32)))]
pub fn mc_compose_models(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &ComposeParams,
    #[spirv(spec_constant(id = 0))] max_steps: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] models: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] gaps: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out: &mut [f32],
) {
    let neighbour = global_id.x;
    if neighbour >= params.neighbours {
        return;
    }

    let past = neighbour < params.past_neighbours;
    let mut acc = Similarity::IDENTITY;
    let mut step = 0;

    loop {
        let gap = read_unchecked(gaps, neighbour * max_steps + step);
        let pair = pair_model(models, gap);

        // Future steps apply after the motion so far, past steps apply before it.
        let mut outer = pair;
        let mut inner = acc;
        if past {
            outer = acc;
            inner = pair;
        }

        acc = then(inner, outer);
        step += 1;

        if step >= max_steps {
            break;
        }
    }

    if past {
        acc = inverse(acc);
    }

    let base = neighbour * AFFINE_WORDS;
    let negated_b = -acc.b;
    write_unchecked(out, base, acc.a);
    write_unchecked(out, base + 1, negated_b);
    write_unchecked(out, base + 2, acc.b);
    write_unchecked(out, base + 3, acc.a);
    write_unchecked(out, base + 4, acc.tx);
    write_unchecked(out, base + 5, acc.ty);
}

/// The pair model in ring slot `gap`, or identity for [NO_PAIR] or an invalid model.
#[inline(always)]
fn pair_model(models: &[f32], gap: u32) -> Similarity {
    let mut pair = Similarity::IDENTITY;

    if gap != NO_PAIR {
        let base = gap * MODEL_WORDS;
        let valid = read_unchecked(models, base + VALID_WORD);
        if valid != 0.0 {
            pair = Similarity {
                a: read_unchecked(models, base),
                b: read_unchecked(models, base + 1),
                tx: read_unchecked(models, base + 2),
                ty: read_unchecked(models, base + 3),
            };
        }
    }

    pair
}

/// `outer` applied after `inner`.
#[inline(always)]
fn then(inner: Similarity, outer: Similarity) -> Similarity {
    let cross_b = outer.b * inner.b;
    let cross_a = outer.b * inner.a;
    let cross_ty = outer.b * inner.ty;
    let scaled_ty = outer.a * inner.ty;
    let a = ffma(outer.a, inner.a, -cross_b);
    let b = ffma(outer.a, inner.b, cross_a);
    let rotated_x = ffma(outer.a, inner.tx, -cross_ty);
    let tx = rotated_x + outer.tx;
    let rotated_y = ffma(outer.b, inner.tx, scaled_ty);
    let ty = rotated_y + outer.ty;

    Similarity { a, b, tx, ty }
}

/// The inverse of `model`, or identity when its zoom is zero.
#[inline(always)]
fn inverse(model: Similarity) -> Similarity {
    let negated_b = -model.b;
    let b_squared = model.b * model.b;
    let norm = ffma(model.a, model.a, b_squared);
    let mut result = Similarity::IDENTITY;

    if norm > 0.0 {
        let reciprocal = 1.0 / norm;
        let a = model.a * reciprocal;
        let b = negated_b * reciprocal;
        let scaled_ty = a * model.ty;
        let rolled_ty = b * model.ty;
        let mapped_x = ffma(a, model.tx, -rolled_ty);
        let mapped_y = ffma(b, model.tx, scaled_ty);
        result = Similarity {
            a,
            b,
            tx: -mapped_x,
            ty: -mapped_y,
        };
    }

    result
}
