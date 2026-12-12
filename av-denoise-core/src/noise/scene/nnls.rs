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

    /// Adds one 4-column observation of `target`, counted `weight` times.
    #[inline]
    pub(crate) fn add_row_4(&mut self, row: &[f64; 4], target: f64, weight: f64) {
        debug_assert_eq!(self.columns, 4, "add_row_4 requires 4 columns");

        let w0 = weight * row[0];
        let w1 = weight * row[1];
        let w2 = weight * row[2];
        let w3 = weight * row[3];

        self.cross[0] += w0 * target;
        self.cross[1] += w1 * target;
        self.cross[2] += w2 * target;
        self.cross[3] += w3 * target;

        self.gram[0] += w0 * row[0];
        self.gram[1] += w0 * row[1];
        self.gram[2] += w0 * row[2];
        self.gram[3] += w0 * row[3];

        self.gram[5] += w1 * row[1];
        self.gram[6] += w1 * row[2];
        self.gram[7] += w1 * row[3];

        self.gram[10] += w2 * row[2];
        self.gram[11] += w2 * row[3];

        self.gram[15] += w3 * row[3];
    }

    /// Adds one sparse observation whose non-zero columns are in `indices` in ascending order.
    #[inline]
    pub(crate) fn add_sparse_row(&mut self, indices: &[usize], values: &[f64], target: f64, weight: f64) {
        let columns = self.columns;
        let count = indices.len();

        for a in 0..count {
            let col_i = indices[a];
            let weighted = weight * values[a];
            self.cross[col_i] += weighted * target;

            let row_start = col_i * columns;
            for b in a..count {
                let col_j = indices[b];
                self.gram[row_start + col_j] += weighted * values[b];
            }
        }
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
