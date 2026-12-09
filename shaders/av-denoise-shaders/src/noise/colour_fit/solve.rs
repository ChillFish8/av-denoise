use super::{COLOUR_FIT_KNOTS, Knots, LAST_KNOT, SUM_DIAGONAL, SUM_OFF_DIAGONAL, SUM_QUANTITIES, SUM_RIGHT};
use crate::helpers::{ffma, fmax, fsqrt, read_unchecked, unroll};

/// The normal equations of the brightness base, as the three bands of a symmetric pentadiagonal
/// matrix and the right-hand side.
#[derive(Copy, Clone)]
struct KnotBands {
    /// The main diagonal.
    diagonal: Knots,
    /// The band one knot off the diagonal.
    first: Knots,
    /// The band two knots off the diagonal.
    second: Knots,
    /// The right-hand side.
    right: Knots,
}

/// The banded Cholesky factor of the normal equations, scaled to a unit diagonal and ridged.
#[derive(Copy, Clone)]
struct KnotFactor {
    /// The factor that scales each knot's row and column to a unit diagonal.
    scale: Knots,
    /// The factor's diagonal.
    diagonal: Knots,
    /// The factor's band one knot below the diagonal.
    first: Knots,
    /// The factor's band two knots below the diagonal.
    second: Knots,
}

/// The knot `offset` knots before `knot`, held at the first knot where a caller never reads it.
const fn knot_before(knot: u32, offset: u32) -> usize {
    knot.saturating_sub(offset) as usize
}

/// The knot `offset` knots after `knot`, held at the last knot where a caller never reads it.
const fn knot_after(knot: u32, offset: u32) -> usize {
    let after = knot + offset;
    let held = if after > LAST_KNOT { LAST_KNOT } else { after };

    held as usize
}

/// Whether a knot sits `offset` knots before `knot`.
const fn has_knot_before(knot: u32, offset: u32) -> bool {
    knot >= offset
}

/// Whether a knot sits `offset` knots after `knot`.
const fn has_knot_after(knot: u32, offset: u32) -> bool {
    knot + offset < COLOUR_FIT_KNOTS
}

/// Solves the brightness base's normal equations from `sums` into one value per knot.
///
/// The matrix is the data's banded part plus `penalty` times the second-difference operator's
/// square, which is pentadiagonal. It is scaled to a unit diagonal, given a small `ridge` so a fit
/// with too few brightness levels stays defined, and solved by a banded Cholesky factorisation with
/// one step of refinement. Each product feeding a running sum is fused into it, which fixes the
/// rounding the driver gives each sum.
#[inline(always)]
pub(super) fn solve_knots(sums: &[f32; SUM_QUANTITIES as usize], penalty: f32, ridge: f32) -> Knots {
    let bands = knot_bands(sums, penalty);
    let factor = factorise(&bands, ridge);

    // The first step solves for the knots and the second for the correction its residual leaves.
    let mut solution: Knots = [0.0; COLOUR_FIT_KNOTS as usize];
    let first_step = solve_scaled(&factor, &bands.right);
    add_step(&mut solution, &first_step, &factor.scale);

    let residual = residual_of(&bands, &solution, ridge);
    let second_step = solve_scaled(&factor, &residual);
    add_step(&mut solution, &second_step, &factor.scale);

    solution
}

/// The bands of the data's normal equations in `sums`, plus `penalty` times the square of the
/// second-difference operator.
#[inline(always)]
fn knot_bands(sums: &[f32; SUM_QUANTITIES as usize], penalty: f32) -> KnotBands {
    let mut diagonal: Knots = [0.0; COLOUR_FIT_KNOTS as usize];
    let mut first: Knots = [0.0; COLOUR_FIT_KNOTS as usize];
    let mut second: Knots = [0.0; COLOUR_FIT_KNOTS as usize];
    let mut right: Knots = [0.0; COLOUR_FIT_KNOTS as usize];

    unroll!(KNOT in 0..17 => {
        let index = KNOT as usize;
        diagonal[index] = read_unchecked(sums, SUM_DIAGONAL + KNOT);
        right[index] = read_unchecked(sums, SUM_RIGHT + KNOT);
        if KNOT < LAST_KNOT {
            first[index] = read_unchecked(sums, SUM_OFF_DIAGONAL + KNOT);
        }
    });

    // Each penalty row is 1, -2, 1 over three neighbouring knots.
    unroll!(ROW in 0..15 => {
        let index = ROW as usize;
        diagonal[index] += penalty;
        diagonal[index + 1] = ffma(4.0, penalty, diagonal[index + 1]);
        diagonal[index + 2] += penalty;
        first[index] = ffma(-2.0, penalty, first[index]);
        first[index + 1] = ffma(-2.0, penalty, first[index + 1]);
        second[index] += penalty;
    });

    KnotBands {
        diagonal,
        first,
        second,
        right,
    }
}

/// The banded Cholesky factor of `bands` scaled to a unit diagonal, with `ridge` on the diagonal.
#[inline(always)]
fn factorise(bands: &KnotBands, ridge: f32) -> KnotFactor {
    let mut scale: Knots = [0.0; COLOUR_FIT_KNOTS as usize];
    unroll!(KNOT in 0..17 => {
        let index = KNOT as usize;
        let positive = fmax(bands.diagonal[index], 1.0e-30);
        let root = fsqrt(positive);
        scale[index] = 1.0 / root;
    });

    let mut diagonal: Knots = [0.0; COLOUR_FIT_KNOTS as usize];
    let mut first: Knots = [0.0; COLOUR_FIT_KNOTS as usize];
    let mut second: Knots = [0.0; COLOUR_FIT_KNOTS as usize];
    unroll!(KNOT in 0..17 => {
        const INDEX: usize = KNOT as usize;
        const PREVIOUS: usize = knot_before(KNOT, 1);
        const SECOND_PREVIOUS: usize = knot_before(KNOT, 2);
        const NEXT: usize = knot_after(KNOT, 1);
        const SECOND_NEXT: usize = knot_after(KNOT, 2);
        const HAS_PREVIOUS: bool = has_knot_before(KNOT, 1);
        const HAS_SECOND_PREVIOUS: bool = has_knot_before(KNOT, 2);
        const HAS_NEXT: bool = has_knot_after(KNOT, 1);
        const HAS_SECOND_NEXT: bool = has_knot_after(KNOT, 2);

        let mut pivot = 1.0 + ridge;
        if HAS_PREVIOUS {
            let above = first[PREVIOUS];
            pivot = ffma(-above, above, pivot);
        }

        if HAS_SECOND_PREVIOUS {
            let above = second[SECOND_PREVIOUS];
            pivot = ffma(-above, above, pivot);
        }

        let positive_pivot = fmax(pivot, 1.0e-12);
        let root = fsqrt(positive_pivot);
        diagonal[INDEX] = root;

        if HAS_NEXT {
            let mut below = bands.first[INDEX] * scale[INDEX] * scale[NEXT];
            if HAS_PREVIOUS {
                let coupling = second[PREVIOUS];
                below = ffma(-coupling, first[PREVIOUS], below);
            }
            first[INDEX] = below / root;
        }

        if HAS_SECOND_NEXT {
            second[INDEX] = bands.second[INDEX] * scale[INDEX] * scale[SECOND_NEXT] / root;
        }
    });

    KnotFactor {
        scale,
        diagonal,
        first,
        second,
    }
}

/// Solves the scaled equations `factor` factorises for the right-hand side `right`, by a forward
/// then a backward substitution.
#[inline(always)]
fn solve_scaled(factor: &KnotFactor, right: &Knots) -> Knots {
    let mut forward: Knots = [0.0; COLOUR_FIT_KNOTS as usize];
    unroll!(KNOT in 0..17 => {
        const INDEX: usize = KNOT as usize;
        const PREVIOUS: usize = knot_before(KNOT, 1);
        const SECOND_PREVIOUS: usize = knot_before(KNOT, 2);
        const HAS_PREVIOUS: bool = has_knot_before(KNOT, 1);
        const HAS_SECOND_PREVIOUS: bool = has_knot_before(KNOT, 2);

        let mut value = right[INDEX] * factor.scale[INDEX];
        if HAS_PREVIOUS {
            let band = factor.first[PREVIOUS];
            value = ffma(-band, forward[PREVIOUS], value);
        }

        if HAS_SECOND_PREVIOUS {
            let band = factor.second[SECOND_PREVIOUS];
            value = ffma(-band, forward[SECOND_PREVIOUS], value);
        }

        forward[INDEX] = value / factor.diagonal[INDEX];
    });

    let mut backward: Knots = [0.0; COLOUR_FIT_KNOTS as usize];
    unroll!(STEP in 0..17 => {
        const KNOT: u32 = LAST_KNOT - STEP;
        const INDEX: usize = KNOT as usize;
        const NEXT: usize = knot_after(KNOT, 1);
        const SECOND_NEXT: usize = knot_after(KNOT, 2);
        const HAS_NEXT: bool = has_knot_after(KNOT, 1);
        const HAS_SECOND_NEXT: bool = has_knot_after(KNOT, 2);

        let mut value = forward[INDEX];
        if HAS_NEXT {
            let band = factor.first[INDEX];
            value = ffma(-band, backward[NEXT], value);
        }

        if HAS_SECOND_NEXT {
            let band = factor.second[INDEX];
            value = ffma(-band, backward[SECOND_NEXT], value);
        }

        backward[INDEX] = value / factor.diagonal[INDEX];
    });

    backward
}

/// Adds a scaled solution `step` to `solution`, undoing the unit-diagonal `scale`.
#[inline(always)]
fn add_step(solution: &mut Knots, step: &Knots, scale: &Knots) {
    unroll!(KNOT in 0..17 => {
        let index = KNOT as usize;
        solution[index] = ffma(step[index], scale[index], solution[index]);
    });
}

/// What the right-hand side of `bands` has left once the matrix with `ridge` times `solution` is
/// taken away.
#[inline(always)]
fn residual_of(bands: &KnotBands, solution: &Knots, ridge: f32) -> Knots {
    let mut residual: Knots = [0.0; COLOUR_FIT_KNOTS as usize];
    unroll!(KNOT in 0..17 => {
        const INDEX: usize = KNOT as usize;
        const PREVIOUS: usize = knot_before(KNOT, 1);
        const SECOND_PREVIOUS: usize = knot_before(KNOT, 2);
        const NEXT: usize = knot_after(KNOT, 1);
        const SECOND_NEXT: usize = knot_after(KNOT, 2);
        const HAS_PREVIOUS: bool = has_knot_before(KNOT, 1);
        const HAS_SECOND_PREVIOUS: bool = has_knot_before(KNOT, 2);
        const HAS_NEXT: bool = has_knot_after(KNOT, 1);
        const HAS_SECOND_NEXT: bool = has_knot_after(KNOT, 2);

        let diagonal = bands.diagonal[INDEX];
        let ridged = ffma(ridge, diagonal, diagonal);
        let mut product = ridged * solution[INDEX];
        if HAS_PREVIOUS {
            product = ffma(bands.first[PREVIOUS], solution[PREVIOUS], product);
        }

        if HAS_SECOND_PREVIOUS {
            product = ffma(bands.second[SECOND_PREVIOUS], solution[SECOND_PREVIOUS], product);
        }

        if HAS_NEXT {
            product = ffma(bands.first[INDEX], solution[NEXT], product);
        }

        if HAS_SECOND_NEXT {
            product = ffma(bands.second[INDEX], solution[SECOND_NEXT], product);
        }

        residual[INDEX] = bands.right[INDEX] - product;
    });

    residual
}
