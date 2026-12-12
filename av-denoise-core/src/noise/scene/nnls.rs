/// The largest design width supported by stack-allocated normal equations.
pub(crate) const MAX_EQUATION_COLUMNS: usize = 9;

/// The pivot below which a dense solve treats its matrix as singular.
const SINGULAR_PIVOT: f64 = 1.0e-300;

/// The share of the largest cross term below which a gradient counts as zero.
const GRADIENT_TOLERANCE: f64 = 1.0e-12;

/// The passes the NNLS outer loop may make per column.
const PASSES_PER_COLUMN: usize = 3;

/// The normal equations of a weighted least squares problem, `gram * x = cross`.
pub(crate) struct NormalEquations {
    columns: usize,
    /// Row-major, `columns` by `columns`. Rows add to the upper triangle only.
    gram: [f64; MAX_EQUATION_COLUMNS * MAX_EQUATION_COLUMNS],
    cross: [f64; MAX_EQUATION_COLUMNS],
}

impl NormalEquations {
    pub(crate) fn new(columns: usize) -> Self {
        assert!(
            columns <= MAX_EQUATION_COLUMNS,
            "normal equations support at most {MAX_EQUATION_COLUMNS} columns"
        );

        Self {
            columns,
            gram: [0.0; MAX_EQUATION_COLUMNS * MAX_EQUATION_COLUMNS],
            cross: [0.0; MAX_EQUATION_COLUMNS],
        }
    }

    /// Adds one observation of `target` with design `row`, counted `weight` times.
    #[inline]
    pub(crate) fn add_row(&mut self, row: &[f64], target: f64, weight: f64) {
        let columns = self.columns;
        debug_assert_eq!(row.len(), columns, "the row has one value per column");

        for (i, &value_i) in row.iter().enumerate() {
            let weighted = weight * value_i;
            self.cross[i] += weighted * target;

            if weighted == 0.0 {
                continue;
            }

            let row_start = i * columns;
            let upper = &mut self.gram[row_start + i..row_start + columns];
            for (cell, &value_j) in upper.iter_mut().zip(&row[i..]) {
                *cell += weighted * value_j;
            }
        }
    }

    /// Builds 4-column equations directly from packed upper-triangle gram and cross vectors.
    pub(crate) fn from_upper_4(upper: [f64; 10], cross_values: [f64; 4]) -> Self {
        let mut equations = Self::new(4);
        equations.cross[0] = cross_values[0];
        equations.cross[1] = cross_values[1];
        equations.cross[2] = cross_values[2];
        equations.cross[3] = cross_values[3];

        equations.gram[0] = upper[0];
        equations.gram[1] = upper[1];
        equations.gram[2] = upper[2];
        equations.gram[3] = upper[3];
        equations.gram[5] = upper[4];
        equations.gram[6] = upper[5];
        equations.gram[7] = upper[6];
        equations.gram[10] = upper[7];
        equations.gram[11] = upper[8];
        equations.gram[15] = upper[9];

        equations
    }

    /// Sets an upper-triangle gram entry at `(row, col)` where `row <= col`.
    #[inline(always)]
    pub(crate) fn set_upper(&mut self, row: usize, col: usize, value: f64) {
        debug_assert!(row <= col && col < self.columns);
        self.gram[row * self.columns + col] = value;
    }

    /// Sets a right-hand-side cross entry at `col`.
    #[inline(always)]
    pub(crate) fn set_cross(&mut self, col: usize, value: f64) {
        debug_assert!(col < self.columns);
        self.cross[col] = value;
    }

    /// The full gram matrix, its lower triangle mirrored from the upper one rows add to.
    fn symmetric_gram(&self) -> [f64; MAX_EQUATION_COLUMNS * MAX_EQUATION_COLUMNS] {
        let columns = self.columns;
        let mut gram = self.gram;

        for row in 0..columns {
            for column in 0..row {
                gram[row * columns + column] = gram[column * columns + row];
            }
        }

        gram
    }

    /// The least squares solution with `ridge` added to the gram diagonal.
    #[cfg(test)]
    pub(crate) fn solve_ridge(&self, ridge: f64) -> Vec<f64> {
        let mut solution = [0.0; MAX_EQUATION_COLUMNS];
        self.solve_ridge_into(ridge, &mut solution);

        solution[..self.columns].to_vec()
    }

    /// Writes the ridge least squares solution into `out[..self.columns]`.
    pub(crate) fn solve_ridge_into(&self, ridge: f64, out: &mut [f64; MAX_EQUATION_COLUMNS]) {
        let mut gram = self.symmetric_gram();
        for i in 0..self.columns {
            gram[i * self.columns + i] += ridge;
        }

        solve_dense_into(&mut gram, &self.cross, self.columns, out);
    }

    /// The least squares solution with every value at least 0, by Lawson and Hanson's active set method.
    #[cfg(test)]
    pub(crate) fn solve_nonnegative(&self) -> Vec<f64> {
        let mut solution = [0.0; MAX_EQUATION_COLUMNS];
        self.solve_nonnegative_into(&mut solution);

        solution[..self.columns].to_vec()
    }

    /// Writes the non-negative least squares solution into `out[..self.columns]`.
    pub(crate) fn solve_nonnegative_into(&self, out: &mut [f64; MAX_EQUATION_COLUMNS]) {
        let full = Self {
            columns: self.columns,
            gram: self.symmetric_gram(),
            cross: self.cross,
        };

        full.solve_full_nonnegative(out);
    }

    /// Lawson and Hanson's outer loop, run on equations whose gram is filled in both triangles.
    ///
    /// A column that enters and leaves without moving the solution is skipped until another one does.
    fn solve_full_nonnegative(&self, solution: &mut [f64; MAX_EQUATION_COLUMNS]) {
        let columns = self.columns;
        let largest_cross = self.cross[..columns]
            .iter()
            .fold(0.0f64, |largest, value| largest.max(value.abs()));
        let tolerance = GRADIENT_TOLERANCE * largest_cross.max(f64::MIN_POSITIVE);

        solution[..columns].fill(0.0);
        let mut passive = [false; MAX_EQUATION_COLUMNS];
        let mut rejected = [false; MAX_EQUATION_COLUMNS];
        let mut gradient = [0.0; MAX_EQUATION_COLUMNS];

        for _ in 0..PASSES_PER_COLUMN * columns.max(1) {
            self.fill_gradient(solution, &mut gradient);
            let entering = (0..columns)
                .filter(|&index| !passive[index] && !rejected[index] && gradient[index] > tolerance)
                .max_by(|&left, &right| gradient[left].total_cmp(&gradient[right]));
            let Some(entering) = entering else {
                break;
            };

            passive[entering] = true;
            let before = *solution;
            self.settle_passive(solution, &mut passive);

            if solution[..columns] == before[..columns] {
                rejected[entering] = true;
            } else {
                rejected[..columns].fill(false);
            }
        }
    }

    /// The negative gradient of the squared error at `solution`, `cross - gram * solution`.
    fn fill_gradient(
        &self,
        solution: &[f64; MAX_EQUATION_COLUMNS],
        gradient: &mut [f64; MAX_EQUATION_COLUMNS],
    ) {
        let columns = self.columns;

        for (i, grad) in gradient.iter_mut().enumerate().take(columns) {
            let gram_row = &self.gram[i * columns..(i + 1) * columns];
            let mut fitted = 0.0;
            for (column, &cell) in gram_row.iter().enumerate() {
                fitted += cell * solution[column];
            }
            *grad = self.cross[i] - fitted;
        }
    }

    /// Lawson and Hanson's inner loop, which moves `solution` towards the passive set's own solution.
    ///
    /// Columns that reach 0 on the way leave the passive set.
    fn settle_passive(
        &self,
        solution: &mut [f64; MAX_EQUATION_COLUMNS],
        passive: &mut [bool; MAX_EQUATION_COLUMNS],
    ) {
        let columns = self.columns;
        let mut candidate = [0.0; MAX_EQUATION_COLUMNS];

        for _ in 0..columns {
            self.passive_solution(passive, &mut candidate);
            let all_positive = (0..columns).all(|index| !passive[index] || candidate[index] > 0.0);
            if all_positive {
                solution[..columns].copy_from_slice(&candidate[..columns]);
                return;
            }

            let blocking = (0..columns)
                .filter(|&index| passive[index] && candidate[index] <= 0.0)
                .map(|index| {
                    let gap = solution[index] - candidate[index];
                    let step = if gap > 0.0 { solution[index] / gap } else { 0.0 };
                    (step, index)
                })
                .min_by(|left, right| left.0.total_cmp(&right.0));
            let Some((step, blocked)) = blocking else {
                return;
            };

            for index in 0..columns {
                solution[index] += step * (candidate[index] - solution[index]);

                let reached_zero = index == blocked || solution[index] <= 0.0;
                if passive[index] && reached_zero {
                    passive[index] = false;
                    solution[index] = 0.0;
                }
            }
        }
    }

    /// The unconstrained solution over the passive columns, 0 elsewhere.
    fn passive_solution(
        &self,
        passive: &[bool; MAX_EQUATION_COLUMNS],
        solution: &mut [f64; MAX_EQUATION_COLUMNS],
    ) {
        let columns = self.columns;
        let mut indices = [0usize; MAX_EQUATION_COLUMNS];
        let mut size = 0;
        for (index, &is_passive) in passive.iter().enumerate().take(columns) {
            if is_passive {
                indices[size] = index;
                size += 1;
            }
        }

        let mut gram = [0.0; MAX_EQUATION_COLUMNS * MAX_EQUATION_COLUMNS];
        let mut cross = [0.0; MAX_EQUATION_COLUMNS];
        for (row_pos, &row) in indices.iter().enumerate().take(size) {
            cross[row_pos] = self.cross[row];
            for (col_pos, &column) in indices.iter().enumerate().take(size) {
                gram[row_pos * size + col_pos] = self.gram[row * columns + column];
            }
        }

        let mut reduced = [0.0; MAX_EQUATION_COLUMNS];
        solve_dense_into(&mut gram, &cross, size, &mut reduced);

        solution[..columns].fill(0.0);
        for (&index, &value) in indices[..size].iter().zip(&reduced[..size]) {
            solution[index] = value;
        }
    }
}

/// Solves `matrix * x = rhs` by Gaussian elimination with partial pivoting.
///
/// `matrix` is row-major and is overwritten. A singular column solves to 0.
fn solve_dense_into(
    matrix: &mut [f64; MAX_EQUATION_COLUMNS * MAX_EQUATION_COLUMNS],
    rhs: &[f64; MAX_EQUATION_COLUMNS],
    size: usize,
    solution: &mut [f64; MAX_EQUATION_COLUMNS],
) {
    let mut values = *rhs;

    for pivot in 0..size {
        let best = (pivot..size)
            .max_by(|&left, &right| {
                let left_value = matrix[left * size + pivot].abs();
                let right_value = matrix[right * size + pivot].abs();
                left_value.total_cmp(&right_value)
            })
            .unwrap_or(pivot);

        if best != pivot {
            for column in 0..size {
                matrix.swap(pivot * size + column, best * size + column);
            }

            values.swap(pivot, best);
        }

        let diagonal = matrix[pivot * size + pivot];
        if diagonal.abs() < SINGULAR_PIVOT {
            continue;
        }

        for row in pivot + 1..size {
            let factor = matrix[row * size + pivot] / diagonal;
            for column in pivot..size {
                matrix[row * size + column] -= factor * matrix[pivot * size + column];
            }

            values[row] -= factor * values[pivot];
        }
    }

    solution[..size].fill(0.0);
    for row in (0..size).rev() {
        let diagonal = matrix[row * size + row];
        if diagonal.abs() < SINGULAR_PIVOT {
            continue;
        }

        let mut known = 0.0;
        for column in row + 1..size {
            known += matrix[row * size + column] * solution[column];
        }
        solution[row] = (values[row] - known) / diagonal;
    }
}
