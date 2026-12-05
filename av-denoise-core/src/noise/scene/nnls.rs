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
    gram: Vec<f64>,
    cross: Vec<f64>,
}

impl NormalEquations {
    pub(crate) fn new(columns: usize) -> Self {
        Self {
            columns,
            gram: vec![0.0; columns * columns],
            cross: vec![0.0; columns],
        }
    }

    /// Adds one observation of `target` with design `row`, counted `weight` times.
    pub(crate) fn add_row(&mut self, row: &[f64], target: f64, weight: f64) {
        debug_assert_eq!(row.len(), self.columns, "the row has one value per column");

        for (i, value_i) in row.iter().enumerate() {
            let weighted = weight * value_i;
            self.cross[i] += weighted * target;

            if weighted == 0.0 {
                continue;
            }

            let upper = &mut self.gram[i * self.columns + i..(i + 1) * self.columns];
            for (cell, value_j) in upper.iter_mut().zip(&row[i..]) {
                *cell += weighted * value_j;
            }
        }
    }

    /// The full gram matrix, its lower triangle mirrored from the upper one rows add to.
    fn symmetric_gram(&self) -> Vec<f64> {
        let columns = self.columns;
        let mut gram = self.gram.clone();

        for row in 0..columns {
            for column in 0..row {
                gram[row * columns + column] = gram[column * columns + row];
            }
        }

        gram
    }

    /// The least squares solution with `ridge` added to the gram diagonal.
    pub(crate) fn solve_ridge(&self, ridge: f64) -> Vec<f64> {
        let mut gram = self.symmetric_gram();
        for i in 0..self.columns {
            gram[i * self.columns + i] += ridge;
        }

        solve_dense(&mut gram, &self.cross, self.columns)
    }

    /// The least squares solution with every value at least 0, by Lawson and Hanson's active set method.
    pub(crate) fn solve_nonnegative(&self) -> Vec<f64> {
        let full = Self {
            columns: self.columns,
            gram: self.symmetric_gram(),
            cross: self.cross.clone(),
        };

        full.solve_full_nonnegative()
    }

    /// Lawson and Hanson's outer loop, run on equations whose gram is filled in both triangles.
    ///
    /// A column that enters and leaves without moving the solution is skipped until another one does.
    fn solve_full_nonnegative(&self) -> Vec<f64> {
        let columns = self.columns;
        let largest_cross = self
            .cross
            .iter()
            .fold(0.0f64, |largest, value| largest.max(value.abs()));
        let tolerance = GRADIENT_TOLERANCE * largest_cross.max(f64::MIN_POSITIVE);

        let mut solution = vec![0.0; columns];
        let mut passive = vec![false; columns];
        let mut rejected = vec![false; columns];

        for _ in 0..PASSES_PER_COLUMN * columns.max(1) {
            let gradient = self.gradient(&solution);
            let entering = (0..columns)
                .filter(|&index| !passive[index] && !rejected[index] && gradient[index] > tolerance)
                .max_by(|&left, &right| gradient[left].total_cmp(&gradient[right]));
            let Some(entering) = entering else {
                break;
            };

            passive[entering] = true;
            let before = solution.clone();
            self.settle_passive(&mut solution, &mut passive);

            if solution == before {
                rejected[entering] = true;
            } else {
                rejected.fill(false);
            }
        }

        solution
    }

    /// The negative gradient of the squared error at `solution`, `cross - gram * solution`.
    fn gradient(&self, solution: &[f64]) -> Vec<f64> {
        let columns = self.columns;

        (0..columns)
            .map(|i| {
                let gram_row = &self.gram[i * columns..(i + 1) * columns];
                let fitted: f64 = gram_row
                    .iter()
                    .zip(solution)
                    .map(|(cell, value)| cell * value)
                    .sum();
                self.cross[i] - fitted
            })
            .collect()
    }

    /// Lawson and Hanson's inner loop, which moves `solution` towards the passive set's own solution.
    ///
    /// Columns that reach 0 on the way leave the passive set.
    fn settle_passive(&self, solution: &mut [f64], passive: &mut [bool]) {
        for _ in 0..self.columns {
            let candidate = self.passive_solution(passive);
            let all_positive = (0..self.columns).all(|index| !passive[index] || candidate[index] > 0.0);
            if all_positive {
                solution.copy_from_slice(&candidate);
                return;
            }

            let blocking = (0..self.columns)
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

            for index in 0..self.columns {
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
    fn passive_solution(&self, passive: &[bool]) -> Vec<f64> {
        let indices: Vec<usize> = (0..self.columns).filter(|&index| passive[index]).collect();
        let size = indices.len();

        let mut gram = Vec::with_capacity(size * size);
        for &row in &indices {
            for &column in &indices {
                gram.push(self.gram[row * self.columns + column]);
            }
        }

        let cross: Vec<f64> = indices.iter().map(|&index| self.cross[index]).collect();
        let reduced = solve_dense(&mut gram, &cross, size);

        let mut solution = vec![0.0; self.columns];
        for (&index, value) in indices.iter().zip(reduced) {
            solution[index] = value;
        }

        solution
    }
}

/// Solves `matrix * x = rhs` by Gaussian elimination with partial pivoting.
///
/// `matrix` is row-major and is overwritten. A singular column solves to 0.
fn solve_dense(matrix: &mut [f64], rhs: &[f64], size: usize) -> Vec<f64> {
    let mut values = rhs.to_vec();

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

    let mut solution = vec![0.0; size];
    for row in (0..size).rev() {
        let diagonal = matrix[row * size + row];
        if diagonal.abs() < SINGULAR_PIVOT {
            continue;
        }

        let known: f64 = (row + 1..size)
            .map(|column| matrix[row * size + column] * solution[column])
            .sum();
        solution[row] = (values[row] - known) / diagonal;
    }

    solution
}
