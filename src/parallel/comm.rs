//! Parallel field operations using Rayon.
//!
//! Provides parallel implementations of common field operations
//! (addition, scaling, residual norm) and a parallel cell loop
//! wrapper for distributing cell-based computations across threads.
//!
//! Also provides parallel sparse linear algebra primitives:
//! - [`par_spmv`] — parallel sparse matrix–vector multiply
//! - [`par_dot`] — parallel dot product
//! - [`par_axpy`] — parallel Y = a*X + Y
//!
//! # Author
//!
//! Shiyuan

use crate::discretization::SparseMatrix;
use rayon::prelude::*;

/// Adds two fields element-wise in parallel.
///
/// Both slices must have the same length. If they differ, the result
/// is computed up to the length of the shorter slice.
///
/// # Arguments
///
/// * `a` - First input field slice.
/// * `b` - Second input field slice.
///
/// # Returns
///
/// A new vector containing `a[i] + b[i]` for each index.
///
/// # Examples
///
/// ```
/// use syfluid::parallel::comm::parallel_field_add;
///
/// let a = vec![1.0, 2.0, 3.0];
/// let b = vec![4.0, 5.0, 6.0];
/// let result = parallel_field_add(&a, &b);
/// assert_eq!(result, vec![5.0, 7.0, 9.0]);
/// ```
pub fn parallel_field_add(a: &[f64], b: &[f64]) -> Vec<f64> {
    let len = a.len().min(b.len());
    a[..len]
        .par_iter()
        .zip(&b[..len])
        .map(|(&ai, &bi)| ai + bi)
        .collect()
}

/// Scales a field by a constant factor in parallel.
///
/// # Arguments
///
/// * `field` - Input field slice.
/// * `factor` - Scaling factor.
///
/// # Returns
///
/// A new vector containing `field[i] * factor` for each index.
///
/// # Examples
///
/// ```
/// use syfluid::parallel::comm::parallel_field_scale;
///
/// let field = vec![1.0, 2.0, 3.0];
/// let result = parallel_field_scale(&field, 2.0);
/// assert_eq!(result, vec![2.0, 4.0, 6.0]);
/// ```
pub fn parallel_field_scale(field: &[f64], factor: f64) -> Vec<f64> {
    field.par_iter().map(|&v| v * factor).collect()
}

/// Computes the L2 norm of a residual field in parallel.
///
/// The L2 norm is defined as `sqrt(sum(residual[i]^2))`.
///
/// # Arguments
///
/// * `residual` - The residual field slice.
///
/// # Returns
///
/// The L2 norm of the residual.
///
/// # Examples
///
/// ```
/// use syfluid::parallel::comm::parallel_residual_norm;
///
/// let residual = vec![3.0, 4.0];
/// let norm = parallel_residual_norm(&residual);
/// assert!((norm - 5.0).abs() < 1e-10);
/// ```
pub fn parallel_residual_norm(residual: &[f64]) -> f64 {
    let sum_sq: f64 = residual.par_iter().map(|&v| v * v).sum();
    sum_sq.sqrt()
}

/// Executes a closure for each cell index in parallel using Rayon.
///
/// This is a convenience wrapper for parallelizing cell-based loops.
/// The closure `f` is invoked with each cell index from `0..num_cells`.
///
/// # Arguments
///
/// * `num_cells` - Number of cells to iterate over.
/// * `f` - Closure to execute for each cell index. Must be `Sync` and `Send`
///   because it will be called from multiple threads.
///
/// # Examples
///
/// ```
/// use syfluid::parallel::comm::par_cell_iter;
/// use std::sync::atomic::{AtomicI64, Ordering};
///
/// let results: Vec<AtomicI64> = (0..100).map(|_| AtomicI64::new(0)).collect();
/// par_cell_iter(100, |i| {
///     results[i].store(i as i64 * 2, Ordering::Relaxed);
/// });
/// assert_eq!(results[5].load(Ordering::Relaxed), 10);
/// ```
pub fn par_cell_iter<F>(num_cells: usize, f: F)
where
    F: Fn(usize) + Sync + Send,
{
    (0..num_cells).into_par_iter().for_each(f);
}

/// Parallel sparse matrix–vector product: **y = A · x**.
///
/// Distributes row computations across Rayon threads. Each thread computes
/// its assigned rows independently, making this embarrassingly parallel
/// since rows do not share write targets.
///
/// # Arguments
///
/// * `matrix` — The sparse matrix `A` in finalized CSR format.
/// * `x`      — The dense vector to multiply.
///
/// # Returns
///
/// `Some(y)` where `y = A * x`, or `None` if the matrix has not been finalized.
///
/// # Panics
///
/// Panics if `x.len() != matrix.n`.
///
/// # Examples
///
/// ```
/// use syfluid::discretization::SparseMatrix;
/// use syfluid::parallel::comm::par_spmv;
///
/// let mut a = SparseMatrix::new(2);
/// a.add_entry(0, 0, 2.0);
/// a.add_entry(0, 1, -1.0);
/// a.add_entry(1, 0, -1.0);
/// a.add_entry(1, 1, 2.0);
/// a.finalize();
///
/// let x = vec![1.0, 1.0];
/// let y = par_spmv(&a, &x).expect("should work on finalized matrix");
/// assert!((y[0] - 1.0).abs() < 1e-14);
/// assert!((y[1] - 1.0).abs() < 1e-14);
/// ```
///
/// # Author
///
/// Shiyuan
pub fn par_spmv(matrix: &SparseMatrix, x: &[f64]) -> Option<Vec<f64>> {
    assert!(x.len() == matrix.n, "vector length mismatch in parallel SpMV");

    if !matrix.is_finalized() {
        return None;
    }

    let n = matrix.n;
    let row_ptr = &matrix.row_ptr;
    let col_idx = &matrix.col_idx;
    let values = &matrix.values;

    let y: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut sum = 0.0f64;
            let start = row_ptr[i];
            let end = row_ptr[i + 1];
            for idx in start..end {
                sum += values[idx] * x[col_idx[idx]];
            }
            sum
        })
        .collect();

    Some(y)
}

/// Parallel dot product of two vectors.
///
/// Computes `a · b = Σ a[i] * b[i]` using Rayon's parallel reduction.
/// Both slices must have the same length; if they differ, the dot product
/// is computed up to the length of the shorter slice.
///
/// # Arguments
///
/// * `a` — First input vector slice.
/// * `b` — Second input vector slice.
///
/// # Returns
///
/// The dot product `a · b`.
///
/// # Examples
///
/// ```
/// use syfluid::parallel::comm::par_dot;
///
/// let a = vec![1.0, 2.0, 3.0];
/// let b = vec![4.0, 5.0, 6.0];
/// let d = par_dot(&a, &b);
/// assert!((d - 32.0).abs() < 1e-10);
/// ```
///
/// # Author
///
/// Shiyuan
pub fn par_dot(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len().min(b.len());
    a[..len].par_iter().zip(&b[..len]).map(|(&ai, &bi)| ai * bi).sum()
}

/// Parallel AXPY operation: **Y = α·X + Y**.
///
/// Computes `y[i] = alpha * x[i] + y[i]` in place for each element,
/// using Rayon's `par_iter` for parallel execution.
///
/// # Arguments
///
/// * `y`     — Target vector (modified in place).
/// * `alpha` — Scaling factor for `x`.
/// * `x`     — Source vector.
///
/// # Panics
///
/// Panics if `x.len() != y.len()`.
///
/// # Examples
///
/// ```
/// use syfluid::parallel::comm::par_axpy;
///
/// let mut y = vec![1.0, 2.0, 3.0];
/// let x = vec![4.0, 5.0, 6.0];
/// par_axpy(&mut y, 2.0, &x);
/// assert_eq!(y, vec![9.0, 12.0, 15.0]);
/// ```
///
/// # Author
///
/// Shiyuan
pub fn par_axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
    assert!(x.len() == y.len(), "vector length mismatch in par_axpy");
    y.par_iter_mut()
        .zip(x.par_iter())
        .for_each(|(yi, &xi)| {
            *yi += alpha * xi;
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parallel_field_add() {
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![5.0, 6.0, 7.0, 8.0];
        let result = parallel_field_add(&a, &b);
        assert_eq!(result, vec![6.0, 8.0, 10.0, 12.0]);
    }

    #[test]
    fn test_parallel_field_add_empty() {
        let a: Vec<f64> = Vec::new();
        let b: Vec<f64> = Vec::new();
        let result = parallel_field_add(&a, &b);
        assert!(result.is_empty());
    }

    #[test]
    fn test_parallel_field_add_unequal_lengths() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0];
        let result = parallel_field_add(&a, &b);
        assert_eq!(result, vec![5.0, 7.0]);
    }

    #[test]
    fn test_parallel_field_scale() {
        let field = vec![1.0, 2.0, 3.0];
        let result = parallel_field_scale(&field, 3.0);
        assert_eq!(result, vec![3.0, 6.0, 9.0]);
    }

    #[test]
    fn test_parallel_field_scale_zero() {
        let field = vec![1.0, 2.0, 3.0];
        let result = parallel_field_scale(&field, 0.0);
        assert_eq!(result, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_parallel_residual_norm() {
        let residual = vec![3.0, 4.0];
        let norm = parallel_residual_norm(&residual);
        assert!((norm - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_parallel_residual_norm_zero() {
        let residual = vec![0.0, 0.0, 0.0];
        let norm = parallel_residual_norm(&residual);
        assert!(norm.abs() < 1e-10);
    }

    #[test]
    fn test_parallel_residual_norm_empty() {
        let residual: Vec<f64> = Vec::new();
        let norm = parallel_residual_norm(&residual);
        assert!(norm.abs() < 1e-10);
    }

    #[test]
    fn test_par_cell_iter() {
        use std::sync::Mutex;
        let num_cells = 1000;
        let results = Mutex::new(vec![0i64; num_cells]);
        par_cell_iter(num_cells, |i| {
            let mut r = results.lock().unwrap();
            r[i] = i as i64 * 2;
        });
        let r = results.lock().unwrap();
        for i in 0..num_cells {
            assert_eq!(r[i], i as i64 * 2);
        }
    }

    #[test]
    fn test_par_cell_iter_empty() {
        // Should not panic with zero cells
        par_cell_iter(0, |_i| {});
    }

    #[test]
    fn test_par_spmv_identity() {
        let n = 4;
        let mut a = SparseMatrix::new(n);
        for i in 0..n {
            a.add_entry(i, i, 1.0);
        }
        a.finalize();

        let x = vec![1.0, 2.0, 3.0, 4.0];
        let y = par_spmv(&a, &x).expect("parallel SpMV should work on finalized matrix");
        for i in 0..n {
            assert!(
                (y[i] - x[i]).abs() < 1e-14,
                "identity parallel SpMV mismatch at row {i}"
            );
        }
    }

    #[test]
    fn test_par_spmv_not_finalized() {
        let a = SparseMatrix::new(2);
        let x = vec![1.0, 1.0];
        assert!(par_spmv(&a, &x).is_none());
    }

    #[test]
    fn test_par_spmv_matches_sequential() {
        let mut a = SparseMatrix::new(3);
        a.add_entry(0, 0, 4.0);
        a.add_entry(0, 1, -1.0);
        a.add_entry(1, 0, -1.0);
        a.add_entry(1, 1, 4.0);
        a.add_entry(1, 2, -1.0);
        a.add_entry(2, 1, -1.0);
        a.add_entry(2, 2, 4.0);
        a.finalize();

        let x = vec![1.0, 2.0, 3.0];
        let seq_y = a.spmv(&x).expect("sequential SpMV should work");
        let par_y = par_spmv(&a, &x).expect("parallel SpMV should work");

        for i in 0..3 {
            assert!(
                (seq_y[i] - par_y[i]).abs() < 1e-14,
                "SpMV mismatch at row {i}: sequential = {}, parallel = {}",
                seq_y[i],
                par_y[i]
            );
        }
    }

    #[test]
    fn test_par_dot_basic() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        let d = par_dot(&a, &b);
        assert!((d - 32.0).abs() < 1e-10);
    }

    #[test]
    fn test_par_dot_empty() {
        let a: Vec<f64> = Vec::new();
        let b: Vec<f64> = Vec::new();
        let d = par_dot(&a, &b);
        assert!(d.abs() < 1e-10);
    }

    #[test]
    fn test_par_dot_orthogonal() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        let d = par_dot(&a, &b);
        assert!(d.abs() < 1e-10);
    }

    #[test]
    fn test_par_axpy_basic() {
        let mut y = vec![1.0, 2.0, 3.0];
        let x = vec![4.0, 5.0, 6.0];
        par_axpy(&mut y, 2.0, &x);
        assert_eq!(y, vec![9.0, 12.0, 15.0]);
    }

    #[test]
    fn test_par_axpy_zero_alpha() {
        let mut y = vec![1.0, 2.0, 3.0];
        let x = vec![4.0, 5.0, 6.0];
        par_axpy(&mut y, 0.0, &x);
        assert_eq!(y, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_par_axpy_unit_alpha() {
        let mut y = vec![1.0, 2.0, 3.0];
        let x = vec![10.0, 20.0, 30.0];
        par_axpy(&mut y, 1.0, &x);
        assert_eq!(y, vec![11.0, 22.0, 33.0]);
    }
}
