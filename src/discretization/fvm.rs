//! Finite Volume Method core framework and field types.
//!
//! Provides the fundamental data structures for FVM discretization:
//!
//! - [`ScalarField`] — a scalar quantity stored at cell centers
//! - [`VectorField`] — a vector quantity stored at cell centers (3 components)
//! - [`SparseMatrix`] — a sparse matrix in Compressed Sparse Row (CSR) format
//! - [`LinearSystem`] — a linear system **A · x = b**
//!
//! # Sparse Matrix Format
//!
//! The [`SparseMatrix`] uses CSR (Compressed Sparse Row) storage, which is
//! efficient for matrix-vector products and is the standard format for
//! iterative solvers in CFD.
//!
//! # Author
//!
//! Shiyuan

use crate::discretization::DiscretizationError;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// ScalarField
// ---------------------------------------------------------------------------

/// A scalar field defined at cell centers.
///
/// Each cell in the mesh has one scalar value. Boundary face values are
/// stored separately to facilitate boundary condition application.
#[derive(Debug, Clone)]
pub struct ScalarField {
    /// Name of the field (e.g. `"pressure"`, `"temperature"`).
    pub name: String,
    /// One value per interior cell.
    pub values: Vec<f64>,
    /// One value per boundary face.
    pub boundary_values: Vec<f64>,
}

impl ScalarField {
    /// Create a new scalar field with all values initialized to zero.
    ///
    /// # Arguments
    ///
    /// * `name`    — field name
    /// * `n_cells` — number of cells (interior)
    /// * `n_boundary_faces` — number of boundary faces
    pub fn zeros(name: &str, n_cells: usize, n_boundary_faces: usize) -> Self {
        Self {
            name: name.to_string(),
            values: vec![0.0; n_cells],
            boundary_values: vec![0.0; n_boundary_faces],
        }
    }

    /// Create a new scalar field with all values initialized to a constant.
    ///
    /// # Arguments
    ///
    /// * `name`    — field name
    /// * `n_cells` — number of cells
    /// * `n_boundary_faces` — number of boundary faces
    /// * `value`   — constant to fill
    pub fn constant(name: &str, n_cells: usize, n_boundary_faces: usize, value: f64) -> Self {
        Self {
            name: name.to_string(),
            values: vec![value; n_cells],
            boundary_values: vec![value; n_boundary_faces],
        }
    }

    /// Returns the number of cell-center values.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` if the field has no cell-center values.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

// ---------------------------------------------------------------------------
// VectorField
// ---------------------------------------------------------------------------

/// A vector field defined at cell centers with three Cartesian components.
///
/// Each component is stored as a separate [`ScalarField`], which makes
/// component-wise operations straightforward and allows reuse of scalar
/// algorithms (gradient, convection, etc.) on each component.
#[derive(Debug, Clone)]
pub struct VectorField {
    /// Name of the vector field (e.g. `"velocity"`).
    pub name: String,
    /// X-component.
    pub x: ScalarField,
    /// Y-component.
    pub y: ScalarField,
    /// Z-component.
    pub z: ScalarField,
}

impl VectorField {
    /// Create a new vector field with all components initialized to zero.
    ///
    /// # Arguments
    ///
    /// * `name`    — field name
    /// * `n_cells` — number of cells
    /// * `n_boundary_faces` — number of boundary faces
    pub fn zeros(name: &str, n_cells: usize, n_boundary_faces: usize) -> Self {
        Self {
            name: name.to_string(),
            x: ScalarField::zeros(&format!("{name}_x"), n_cells, n_boundary_faces),
            y: ScalarField::zeros(&format!("{name}_y"), n_cells, n_boundary_faces),
            z: ScalarField::zeros(&format!("{name}_z"), n_cells, n_boundary_faces),
        }
    }

    /// Create a new vector field with all components initialized to a constant vector.
    ///
    /// # Arguments
    ///
    /// * `name`    — field name
    /// * `n_cells` — number of cells
    /// * `n_boundary_faces` — number of boundary faces
    /// * `vx`, `vy`, `vz` — constant components
    pub fn constant(
        name: &str,
        n_cells: usize,
        n_boundary_faces: usize,
        vx: f64,
        vy: f64,
        vz: f64,
    ) -> Self {
        Self {
            name: name.to_string(),
            x: ScalarField::constant(&format!("{name}_x"), n_cells, n_boundary_faces, vx),
            y: ScalarField::constant(&format!("{name}_y"), n_cells, n_boundary_faces, vy),
            z: ScalarField::constant(&format!("{name}_z"), n_cells, n_boundary_faces, vz),
        }
    }

    /// Returns the number of cell-center values (same for each component).
    pub fn len(&self) -> usize {
        self.x.len()
    }

    /// Returns `true` if the field has no cell-center values.
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }
}

// ---------------------------------------------------------------------------
// SparseMatrix (CSR)
// ---------------------------------------------------------------------------

/// A sparse matrix stored in Compressed Sparse Row (CSR) format.
///
/// CSR is the standard sparse matrix format for iterative solvers.
/// The matrix is built incrementally using [`add_entry`](Self::add_entry) /
/// [`add_to_entry`](Self::add_to_entry), then compressed with
/// [`finalize`](Self::finalize).
///
/// # Layout
///
/// ```text
/// row_ptr:  [0, nnz_0, nnz_0+nnz_1, ..., total_nnz]
/// col_idx:  column indices of non-zero entries (row-major)
/// values:   values of non-zero entries (row-major)
/// ```
#[derive(Debug, Clone)]
pub struct SparseMatrix {
    /// Number of rows (and columns for a square matrix).
    pub n: usize,
    /// CSR row pointers. Length = `n + 1`.
    pub row_ptr: Vec<usize>,
    /// CSR column indices. Length = number of non-zeros.
    pub col_idx: Vec<usize>,
    /// CSR values. Length = number of non-zeros.
    pub values: Vec<f64>,
    /// Whether the matrix has been finalized (CSR compressed).
    finalized: bool,
    /// Temporary COO-style storage used before finalization.
    /// Maps (row, col) -> value for accumulation.
    coo: HashMap<(usize, usize), f64>,
}

impl SparseMatrix {
    /// Create a new empty `n × n` sparse matrix.
    ///
    /// Entries are added with [`add_entry`](Self::add_entry) or
    /// [`add_to_entry`](Self::add_to_entry), then compressed with
    /// [`finalize`](Self::finalize).
    pub fn new(n: usize) -> Self {
        Self {
            n,
            row_ptr: vec![0; n + 1],
            col_idx: Vec::new(),
            values: Vec::new(),
            finalized: false,
            coo: HashMap::new(),
        }
    }

    /// Add a value to entry `(row, col)`.
    ///
    /// If the entry already exists, the value is added to it (accumulated).
    /// This method can only be called before [`finalize`](Self::finalize).
    ///
    /// # Panics
    ///
    /// Panics if `row >= n` or `col >= n`.
    pub fn add_entry(&mut self, row: usize, col: usize, value: f64) {
        assert!(row < self.n, "row index {row} out of bounds (n={})", self.n);
        assert!(col < self.n, "col index {col} out of bounds (n={})", self.n);
        assert!(!self.finalized, "cannot add entries to a finalized matrix");

        *self.coo.entry((row, col)).or_insert(0.0) += value;
    }

    /// Add `value` to an existing entry `(row, col)`.
    ///
    /// This is an alias for [`add_entry`](Self::add_entry) before finalization.
    /// After finalization, it performs a direct CSR lookup.
    ///
    /// # Panics
    ///
    /// Panics if `row >= n` or `col >= n`.
    pub fn add_to_entry(&mut self, row: usize, col: usize, value: f64) {
        assert!(row < self.n, "row index {row} out of bounds (n={})", self.n);
        assert!(col < self.n, "col index {col} out of bounds (n={})", self.n);

        if !self.finalized {
            *self.coo.entry((row, col)).or_insert(0.0) += value;
        } else {
            let start = self.row_ptr[row];
            let end = self.row_ptr[row + 1];
            for idx in start..end {
                if self.col_idx[idx] == col {
                    self.values[idx] += value;
                    return;
                }
            }
            // Entry does not exist in finalized matrix; insert into sorted CSR.
            self.insert_into_finalized(row, col, value);
        }
    }

    /// Set the diagonal entry `(row, row)` to `value`, overwriting any existing value.
    ///
    /// # Panics
    ///
    /// Panics if `row >= n`.
    pub fn set_diagonal(&mut self, row: usize, value: f64) {
        assert!(row < self.n, "row index {row} out of bounds (n={})", self.n);

        if !self.finalized {
            self.coo.insert((row, row), value);
        } else {
            let start = self.row_ptr[row];
            let end = self.row_ptr[row + 1];
            for idx in start..end {
                if self.col_idx[idx] == row {
                    self.values[idx] = value;
                    return;
                }
            }
            self.insert_into_finalized(row, row, value);
        }
    }

    /// Insert a new entry into a finalized CSR matrix.
    ///
    /// This is expensive (O(nnz_in_row)) but necessary for correctness
    /// when `add_to_entry` / `set_diagonal` is called after finalization.
    fn insert_into_finalized(&mut self, row: usize, col: usize, value: f64) {
        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];

        // Find insertion point to keep col_idx sorted
        let insert_pos = self.col_idx[start..end]
            .binary_search(&col)
            .unwrap_or_else(|pos| pos)
            + start;

        self.col_idx.insert(insert_pos, col);
        self.values.insert(insert_pos, value);

        // Update row_ptr for all subsequent rows
        for r in (row + 1)..=self.n {
            self.row_ptr[r] += 1;
        }
    }

    /// Finalize the matrix: convert COO accumulation to CSR format.
    ///
    /// Sorts entries within each row by column index and compresses
    /// the storage. Must be called before [`spmv`](Self::spmv).
    pub fn finalize(&mut self) {
        if self.finalized {
            return;
        }

        let n = self.n;
        // Group entries by row
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for ((r, c), v) in self.coo.drain() {
            rows[r].push((c, v));
        }

        // Sort each row by column index and build CSR arrays
        self.row_ptr = vec![0; n + 1];
        self.col_idx = Vec::new();
        self.values = Vec::new();

        for r in 0..n {
            rows[r].sort_by_key(|(c, _)| *c);
            // Merge duplicate columns (shouldn't happen due to HashMap, but be safe)
            let mut deduped: Vec<(usize, f64)> = Vec::new();
            for (c, v) in rows[r].drain(..) {
                if let Some(last) = deduped.last_mut() {
                    if last.0 == c {
                        last.1 += v;
                        continue;
                    }
                }
                deduped.push((c, v));
            }

            self.row_ptr[r + 1] = self.row_ptr[r] + deduped.len();
            for (c, v) in deduped {
                self.col_idx.push(c);
                self.values.push(v);
            }
        }

        self.finalized = true;
    }

    /// Sparse matrix–vector product: **y = A · x**.
    ///
    /// # Errors
    ///
    /// Returns [`DiscretizationError::MatrixNotFinalized`] if the matrix
    /// has not been finalized yet.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != n`.
    pub fn spmv(&self, x: &[f64]) -> Result<Vec<f64>, DiscretizationError> {
        assert!(x.len() == self.n, "vector length mismatch in SpMV");

        if !self.finalized {
            return Err(DiscretizationError::MatrixNotFinalized);
        }

        let mut y = vec![0.0; self.n];
        for i in 0..self.n {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            for idx in start..end {
                y[i] += self.values[idx] * x[self.col_idx[idx]];
            }
        }
        Ok(y)
    }

    /// Returns the number of non-zero entries.
    pub fn nnz(&self) -> usize {
        if self.finalized {
            self.values.len()
        } else {
            self.coo.len()
        }
    }

    /// Returns `true` if the matrix has been finalized.
    pub fn is_finalized(&self) -> bool {
        self.finalized
    }

    /// Get the value at `(row, col)` if it exists.
    ///
    /// Returns `None` if the entry is structurally zero.
    pub fn get(&self, row: usize, col: usize) -> Option<f64> {
        if !self.finalized {
            return self.coo.get(&(row, col)).copied();
        }
        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];
        self.col_idx[start..end]
            .binary_search(&col)
            .ok()
            .map(|idx| self.values[start + idx])
    }
}

// ---------------------------------------------------------------------------
// LinearSystem
// ---------------------------------------------------------------------------

/// A linear system **A · x = b** arising from FVM discretization.
///
/// The matrix `A` is stored in CSR format and the right-hand side `b`
/// is a dense vector.
#[derive(Debug, Clone)]
pub struct LinearSystem {
    /// The coefficient matrix **A**.
    pub matrix: SparseMatrix,
    /// The right-hand side vector **b**.
    pub rhs: Vec<f64>,
}

impl LinearSystem {
    /// Create a new linear system of size `n` with an empty matrix and zero RHS.
    pub fn new(n: usize) -> Self {
        Self {
            matrix: SparseMatrix::new(n),
            rhs: vec![0.0; n],
        }
    }

    /// Finalize the coefficient matrix.
    pub fn finalize(&mut self) {
        self.matrix.finalize();
    }

    /// Returns the system size (number of equations).
    pub fn size(&self) -> usize {
        self.rhs.len()
    }

    /// Compute the residual **r = b − A · x**.
    ///
    /// # Errors
    ///
    /// Returns an error if the matrix has not been finalized.
    pub fn residual(&self, x: &[f64]) -> Result<Vec<f64>, DiscretizationError> {
        let ax = self.matrix.spmv(x)?;
        let r: Vec<f64> = self
            .rhs
            .iter()
            .zip(ax.iter())
            .map(|(bi, axi)| bi - axi)
            .collect();
        Ok(r)
    }

    /// Compute the L2-norm of the residual **‖b − A · x‖₂**.
    pub fn residual_norm(&self, x: &[f64]) -> Result<f64, DiscretizationError> {
        let r = self.residual(x)?;
        Ok(r.iter().map(|ri| ri * ri).sum::<f64>().sqrt())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scalar_field_zeros() {
        let f = ScalarField::zeros("T", 10, 4);
        assert_eq!(f.values.len(), 10);
        assert_eq!(f.boundary_values.len(), 4);
        assert!(f.values.iter().all(|&v| v == 0.0));
        assert!(f.boundary_values.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_scalar_field_constant() {
        let f = ScalarField::constant("p", 5, 2, 3.14);
        assert_eq!(f.values.len(), 5);
        assert!(f.values.iter().all(|&v| (v - 3.14).abs() < 1e-15));
    }

    #[test]
    fn test_vector_field_zeros() {
        let v = VectorField::zeros("U", 8, 3);
        assert_eq!(v.x.values.len(), 8);
        assert_eq!(v.y.values.len(), 8);
        assert_eq!(v.z.values.len(), 8);
    }

    #[test]
    fn test_sparse_matrix_identity_spmv() {
        let n = 4;
        let mut a = SparseMatrix::new(n);
        for i in 0..n {
            a.add_entry(i, i, 1.0);
        }
        a.finalize();

        let x = vec![1.0, 2.0, 3.0, 4.0];
        let y = a.spmv(&x).expect("SpMV failed");
        for i in 0..n {
            assert!((y[i] - x[i]).abs() < 1e-14, "identity SpMV mismatch at row {i}");
        }
    }

    #[test]
    fn test_sparse_matrix_tridiag_spmv() {
        // 2x2 system: [[2, -1], [-1, 2]]
        let n = 2;
        let mut a = SparseMatrix::new(n);
        a.add_entry(0, 0, 2.0);
        a.add_entry(0, 1, -1.0);
        a.add_entry(1, 0, -1.0);
        a.add_entry(1, 1, 2.0);
        a.finalize();

        let x = vec![1.0, 1.0];
        let y = a.spmv(&x).expect("SpMV failed");
        assert!((y[0] - 1.0).abs() < 1e-14);
        assert!((y[1] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_sparse_matrix_accumulation() {
        let mut a = SparseMatrix::new(2);
        a.add_entry(0, 0, 1.0);
        a.add_entry(0, 0, 2.0); // should accumulate to 3.0
        a.add_entry(1, 1, 5.0);
        a.finalize();

        let x = vec![1.0, 1.0];
        let y = a.spmv(&x).expect("SpMV failed");
        assert!((y[0] - 3.0).abs() < 1e-14);
        assert!((y[1] - 5.0).abs() < 1e-14);
    }

    #[test]
    fn test_sparse_matrix_set_diagonal() {
        let mut a = SparseMatrix::new(3);
        a.add_entry(0, 0, 1.0);
        a.add_entry(1, 1, 1.0);
        a.add_entry(2, 2, 1.0);
        a.finalize();

        a.set_diagonal(1, 10.0);
        assert!((a.get(1, 1).expect("should exist") - 10.0).abs() < 1e-14);
    }

    #[test]
    fn test_sparse_matrix_add_to_entry_after_finalize() {
        let mut a = SparseMatrix::new(2);
        a.add_entry(0, 0, 2.0);
        a.add_entry(1, 1, 3.0);
        a.finalize();

        a.add_to_entry(0, 0, 5.0);
        assert!((a.get(0, 0).expect("should exist") - 7.0).abs() < 1e-14);
    }

    #[test]
    fn test_sparse_matrix_get() {
        let mut a = SparseMatrix::new(2);
        a.add_entry(0, 1, 4.0);
        a.finalize();

        assert_eq!(a.get(0, 0), None);
        assert!((a.get(0, 1).expect("should exist") - 4.0).abs() < 1e-14);
    }

    #[test]
    fn test_sparse_matrix_not_finalized_error() {
        let a = SparseMatrix::new(2);
        let result = a.spmv(&[1.0, 1.0]);
        assert!(result.is_err());
    }

    #[test]
    fn test_linear_system_residual() {
        let mut ls = LinearSystem::new(2);
        ls.matrix.add_entry(0, 0, 1.0);
        ls.matrix.add_entry(1, 1, 1.0);
        ls.rhs = vec![3.0, 5.0];
        ls.finalize();

        let x = vec![3.0, 5.0];
        let r = ls.residual(&x).expect("residual failed");
        assert!((r[0]).abs() < 1e-14);
        assert!((r[1]).abs() < 1e-14);
    }

    #[test]
    fn test_linear_system_residual_norm() {
        let mut ls = LinearSystem::new(2);
        ls.matrix.add_entry(0, 0, 1.0);
        ls.matrix.add_entry(1, 1, 1.0);
        ls.rhs = vec![1.0, 0.0];
        ls.finalize();

        let x = vec![0.0, 0.0];
        let norm = ls.residual_norm(&x).expect("residual_norm failed");
        assert!((norm - 1.0).abs() < 1e-14);
    }
}
