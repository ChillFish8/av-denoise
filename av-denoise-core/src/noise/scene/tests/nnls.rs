use crate::noise::scene::nnls::NormalEquations;

const TOLERANCE: f64 = 1.0e-9;

fn equations(rows: &[[f64; 2]], targets: &[f64]) -> NormalEquations {
    let mut equations = NormalEquations::new(2);
    for (row, target) in rows.iter().zip(targets) {
        equations.add_row(row, *target, 1.0);
    }

    equations
}

fn assert_close(solution: &[f64], expected: &[f64]) {
    for (value, wanted) in solution.iter().zip(expected) {
        assert!(
            (value - wanted).abs() < TOLERANCE,
            "solution {solution:?}, expected {expected:?}"
        );
    }
}

#[test]
fn nnls_matches_known_solutions() {
    let identity = [[1.0, 0.0], [0.0, 1.0]];

    let positive = equations(&identity, &[2.0, 3.0]);
    let solution = positive.solve_nonnegative();
    assert_close(&solution, &[2.0, 3.0]);

    // Unconstrained 7/3 and -5/3. With x2 held at 0 the best x1 is (1 + 2) / 2.
    let clamped = equations(&[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], &[1.0, 2.0, -3.0]);
    let solution = clamped.solve_nonnegative();
    assert_close(&solution, &[1.5, 0.0]);

    // Column 0 enters first, then the solution steps back to column 1 alone.
    let backtracking = equations(&[[-2.0, -1.0], [3.0, 1.0], [-3.0, -1.0]], &[-3.0, 2.0, -1.0]);
    let solution = backtracking.solve_nonnegative();
    assert_close(&solution, &[0.0, 2.0]);

    let negative = equations(&identity, &[-1.0, -2.0]);
    let solution = negative.solve_nonnegative();
    assert_close(&solution, &[0.0, 0.0]);
}

#[test]
fn nnls_skips_a_column_it_cannot_move() {
    // Column 0's gram is below the singular pivot, so it enters and leaves without moving.
    let system = equations(&[[1.0e-155, 0.0], [0.0, 1.0]], &[1.0e150, 1.0e-6]);

    let solution = system.solve_nonnegative();
    assert_eq!(solution[0], 0.0);
    assert!((solution[1] - 1.0e-6).abs() < 1.0e-12, "solution {solution:?}");
}

#[test]
fn ridge_solve_matches_a_known_solution() {
    let rows = [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let system = equations(&rows, &[1.0, 3.0, 2.0]);

    let solution = system.solve_ridge(0.0);
    assert_close(&solution, &[1.0, 2.0]);
}
