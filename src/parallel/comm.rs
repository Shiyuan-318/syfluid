//! Parallel field operations using Rayon.
//!
//! Provides parallel implementations of common field operations
//! (addition, scaling, residual norm) and a parallel cell loop
//! wrapper for distributing cell-based computations across threads.
//!
//! # Author
//!
//! Shiyuan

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
}
