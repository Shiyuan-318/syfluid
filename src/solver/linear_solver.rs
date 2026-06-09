//! Iterative linear solvers for sparse systems.
//!
//! Provides Krylov-subspace methods for solving linear systems `Ax = b` where
//! `A` is a sparse matrix in CSR format:
//!
//! - **Conjugate Gradient (CG)** — For symmetric positive definite systems.
//! - **BiCGSTAB** — For general non-symmetric systems.
//! - **GMRES(m)** — Generalised Minimal Residual with restart, for non-symmetric systems.
//!
//! Also provides ILU0 preconditioning via [`ILU0Preconditioner`].
//!
//! # Author
//!
//! Shiyuan

use crate::discretization::SparseMatrix;

// ---------------------------------------------------------------------------
// Configuration & result types
// ---------------------------------------------------------------------------

/// Configuration for an iterative linear solver.
#[derive(Debug, Clone)]
pub struct SolverConfig {
    /// Maximum number of iterations before giving up.
    pub max_iterations: usize,
    /// Convergence tolerance on the relative residual ‖r‖/‖b‖.
    pub tolerance: f64,
    /// Preconditioner to apply.
    pub preconditioner: PreconditionerType,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            tolerance: 1e-10,
            preconditioner: PreconditionerType::None,
        }
    }
}

/// Choice of preconditioner.
#[derive(Debug, Clone)]
pub enum PreconditionerType {
    /// No preconditioning (identity).
    None,
    /// Incomplete LU factorisation with zero fill-in.
    ILU0,
    /// Incomplete LU factorisation with threshold and fill control.
    ILUT {
        /// Maximum number of non-zeros per row in L and U.
        fill: usize,
        /// Drop tolerance for small entries.
        drop_tolerance: f64,
    },
}

/// Result returned by every iterative solver.
#[derive(Debug, Clone)]
pub struct SolverResult {
    /// Approximate solution vector.
    pub solution: Vec<f64>,
    /// Number of iterations performed.
    pub iterations: usize,
    /// Relative residual at each iteration.
    pub residual_history: Vec<f64>,
    /// Whether the solver converged within the tolerance.
    pub converged: bool,
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// Compute the Euclidean norm of a vector.
fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Compute `y = alpha * x + y` (axpy).
fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
    for (yi, xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi;
    }
}

/// Compute the dot product of two vectors.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(ai, bi)| ai * bi).sum()
}

/// Compute `r = b - A * x`.
///
/// Returns `None` if the matrix has not been finalized.
fn compute_residual(matrix: &SparseMatrix, x: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    let ax = matrix.spmv(x).ok()?;
    let mut r = b.to_vec();
    axpy(&mut r, -1.0, &ax);
    Some(r)
}

// ---------------------------------------------------------------------------
// ILU0 Preconditioner
// ---------------------------------------------------------------------------

/// ILU(0) preconditioner — incomplete LU factorisation with zero fill-in.
///
/// The factorisation reuses the sparsity pattern of the original matrix.
/// At construction time the L and U factors are computed and stored in
/// separate CSR structures so that the solve step `L U x = b` can be
/// performed efficiently via forward/back substitution.
///
/// # Author
///
/// Shiyuan
#[derive(Debug, Clone)]
pub struct ILU0Preconditioner {
    /// Row pointers for L (lower triangular, unit diagonal, CSR).
    l_row_ptr: Vec<usize>,
    /// Column indices for L.
    l_col_idx: Vec<usize>,
    /// Values for L.
    l_values: Vec<f64>,
    /// Row pointers for U (upper triangular, CSR).
    u_row_ptr: Vec<usize>,
    /// Column indices for U.
    u_col_idx: Vec<usize>,
    /// Values for U.
    u_values: Vec<f64>,
}

impl ILU0Preconditioner {
    /// Build the ILU(0) factorisation of `matrix`.
    ///
    /// The algorithm follows the standard IKJ version of Gaussian elimination
    /// that only updates entries already present in the sparsity pattern of
    /// the original matrix.
    ///
    /// # Panics
    ///
    /// Panics if the matrix has not been finalised (empty CSR structure).
    pub fn new(matrix: &SparseMatrix) -> Self {
        let n = matrix.n;
        assert!(n > 0, "ILU0 requires a non-empty matrix");

        // We work on a dense copy of the non-zero entries indexed by (row, col).
        // For ILU0 we only keep entries that exist in the original pattern.
        let mut aij: Vec<std::collections::HashMap<usize, f64>> =
            vec![std::collections::HashMap::new(); n];

        for i in 0..n {
            let start = matrix.row_ptr[i];
            let end = matrix.row_ptr[i + 1];
            for jj in start..end {
                let col = matrix.col_idx[jj];
                let val = matrix.values[jj];
                aij[i].insert(col, val);
            }
        }

        // IKJ factorisation — only update entries that already exist.
        for i in 1..n {
            let row_start = matrix.row_ptr[i];
            let row_end = matrix.row_ptr[i + 1];

            for jj in row_start..row_end {
                let k = matrix.col_idx[jj];
                if k >= i {
                    break;
                }
                let a_kk = *aij[k].get(&k).unwrap_or(&1.0);
                if a_kk.abs() < 1e-30 {
                    continue;
                }
                let a_ik = *aij[i].get(&k).unwrap_or(&0.0) / a_kk;
                aij[i].insert(k, a_ik);

                // Update remaining entries: a_ij -= a_ik * a_kj
                let k_start = matrix.row_ptr[k];
                let k_end = matrix.row_ptr[k + 1];
                for ll in k_start..k_end {
                    let j = matrix.col_idx[ll];
                    if j <= k {
                        continue;
                    }
                    if aij[i].contains_key(&j) {
                        let a_kj = *aij[k].get(&j).unwrap_or(&0.0);
                        let old = *aij[i].get(&j).unwrap_or(&0.0);
                        aij[i].insert(j, old - a_ik * a_kj);
                    }
                }
            }
        }

        // Split into L and U.
        let mut l_row_ptr = vec![0usize; n + 1];
        let mut l_col_idx = Vec::new();
        let mut l_values = Vec::new();
        let mut u_row_ptr = vec![0usize; n + 1];
        let mut u_col_idx = Vec::new();
        let mut u_values = Vec::new();

        for i in 0..n {
            let row = &aij[i];
            let mut l_entries: Vec<(usize, f64)> = Vec::new();
            let mut u_entries: Vec<(usize, f64)> = Vec::new();

            for (&col, &val) in row.iter() {
                if col < i {
                    l_entries.push((col, val));
                } else {
                    // col >= i: diagonal and upper part go into U
                    u_entries.push((col, val));
                }
            }

            l_entries.sort_by_key(|e| e.0);
            u_entries.sort_by_key(|e| e.0);

            l_row_ptr[i + 1] = l_row_ptr[i] + l_entries.len();
            for (col, val) in l_entries {
                l_col_idx.push(col);
                l_values.push(val);
            }

            u_row_ptr[i + 1] = u_row_ptr[i] + u_entries.len();
            for (col, val) in u_entries {
                u_col_idx.push(col);
                u_values.push(val);
            }
        }

        Self {
            l_row_ptr,
            l_col_idx,
            l_values,
            u_row_ptr,
            u_col_idx,
            u_values,
        }
    }

    /// Solve `L U x = b` via forward substitution on `L` then back substitution on `U`.
    ///
    /// L is unit lower triangular (diagonal is implicit 1.0).
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = b.len();

        // Forward substitution: L y = b  (L has unit diagonal)
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut sum = b[i];
            let start = self.l_row_ptr[i];
            let end = self.l_row_ptr[i + 1];
            for jj in start..end {
                let col = self.l_col_idx[jj];
                sum -= self.l_values[jj] * y[col];
            }
            y[i] = sum; // diagonal = 1.0
        }

        // Back substitution: U x = y
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            let start = self.u_row_ptr[i];
            let end = self.u_row_ptr[i + 1];
            for jj in start..end {
                let col = self.u_col_idx[jj];
                if col != i {
                    sum -= self.u_values[jj] * x[col];
                }
            }
            // Find diagonal entry of U for row i
            let diag = self.u_values
                [self.u_row_ptr[i]..self.u_row_ptr[i + 1]]
                .iter()
                .zip(self.u_col_idx[self.u_row_ptr[i]..self.u_row_ptr[i + 1]].iter())
                .find(|pair| *pair.1 == i)
                .map(|pair| *pair.0)
                .unwrap_or(1.0);
            if diag.abs() < 1e-30 {
                x[i] = sum;
            } else {
                x[i] = sum / diag;
            }
        }

        x
    }
}

// ---------------------------------------------------------------------------
// Apply preconditioner
// ---------------------------------------------------------------------------

/// Apply the configured preconditioner to a vector `r`, returning `M⁻¹ r`.
fn apply_preconditioner(config: &PreconditionerType, matrix: &SparseMatrix, r: &[f64]) -> Vec<f64> {
    match config {
        PreconditionerType::None => r.to_vec(),
        PreconditionerType::ILU0 => {
            let prec = ILU0Preconditioner::new(matrix);
            prec.solve(r)
        }
        PreconditionerType::ILUT {
            fill: _,
            drop_tolerance: _,
        } => {
            // ILUT falls back to ILU0 for now.
            let prec = ILU0Preconditioner::new(matrix);
            prec.solve(r)
        }
    }
}

// ---------------------------------------------------------------------------
// Conjugate Gradient
// ---------------------------------------------------------------------------

/// Conjugate Gradient (CG) solver for symmetric positive definite systems.
///
/// The CG method is the method of choice for large, sparse, symmetric positive
/// definite linear systems. It converges in at most `n` iterations in exact
/// arithmetic, and typically much faster when the eigenvalues are clustered.
///
/// # Arguments
///
/// * `matrix` — The SPD coefficient matrix `A`.
/// * `rhs` — The right-hand side vector `b`.
/// * `initial_guess` — Starting vector `x₀`.
/// * `config` — Solver configuration (max iterations, tolerance, preconditioner).
///
/// # Returns
///
/// A [`SolverResult`] containing the approximate solution, iteration count,
/// residual history, and convergence flag.
///
/// # Author
///
/// Shiyuan
pub fn conjugate_gradient(
    matrix: &SparseMatrix,
    rhs: &[f64],
    initial_guess: &[f64],
    config: &SolverConfig,
) -> SolverResult {
    let _n = matrix.n;
    let mut x = initial_guess.to_vec();
    let mut residual_history = Vec::new();

    // r₀ = b - A x₀
    let mut r = match compute_residual(matrix, &x, rhs) {
        Some(r) => r,
        None => {
            return SolverResult {
                solution: x,
                iterations: 0,
                residual_history,
                converged: false,
            };
        }
    };

    let rhs_norm = norm(rhs);
    if rhs_norm < 1e-30 {
        return SolverResult {
            solution: x,
            iterations: 0,
            residual_history,
            converged: true,
        };
    }

    // Apply preconditioner: z₀ = M⁻¹ r₀
    let mut z = apply_preconditioner(&config.preconditioner, matrix, &r);
    let mut p = z.clone();

    let mut rz = dot(&r, &z);
    let mut iter = 0;

    loop {
        let r_norm = norm(&r);
        let rel_res = r_norm / rhs_norm;
        residual_history.push(rel_res);

        if rel_res < config.tolerance {
            return SolverResult {
                solution: x,
                iterations: iter,
                residual_history,
                converged: true,
            };
        }

        if iter >= config.max_iterations {
            return SolverResult {
                solution: x,
                iterations: iter,
                residual_history,
                converged: false,
            };
        }

        // α = (rᵀ z) / (pᵀ A p)
        let ap = match matrix.spmv(&p) {
            Ok(v) => v,
            Err(_) => {
                return SolverResult {
                    solution: x,
                    iterations: iter,
                    residual_history,
                    converged: false,
                };
            }
        };
        let pap = dot(&p, &ap);
        if pap.abs() < 1e-30 {
            return SolverResult {
                solution: x,
                iterations: iter,
                residual_history,
                converged: false,
            };
        }
        let alpha = rz / pap;

        // x ← x + α p
        axpy(&mut x, alpha, &p);

        // r ← r - α A p
        axpy(&mut r, -alpha, &ap);

        // z = M⁻¹ r
        z = apply_preconditioner(&config.preconditioner, matrix, &r);

        let rz_new = dot(&r, &z);
        let beta = rz_new / rz;

        // p ← z + β p
        for pi in p.iter_mut() {
            *pi *= beta;
        }
        axpy(&mut p, 1.0, &z);

        rz = rz_new;
        iter += 1;
    }
}

// ---------------------------------------------------------------------------
// BiCGSTAB
// ---------------------------------------------------------------------------

/// BiCGSTAB (Biconjugate Gradient Stabilised) solver for non-symmetric systems.
///
/// BiCGSTAB avoids the irregular convergence behaviour of BiCG by replacing the
/// polynomial residual update with a stabilisation step. It is suitable for
/// general (non-symmetric, indefinite) sparse linear systems.
///
/// # Arguments
///
/// * `matrix` — The coefficient matrix `A` (need not be symmetric).
/// * `rhs` — The right-hand side vector `b`.
/// * `initial_guess` — Starting vector `x₀`.
/// * `config` — Solver configuration.
///
/// # Returns
///
/// A [`SolverResult`] with the approximate solution and convergence information.
///
/// # Author
///
/// Shiyuan
pub fn bicgstab(
    matrix: &SparseMatrix,
    rhs: &[f64],
    initial_guess: &[f64],
    config: &SolverConfig,
) -> SolverResult {
    let n = matrix.n;
    let mut x = initial_guess.to_vec();
    let mut residual_history = Vec::new();

    // r₀ = b - A x₀
    let mut r = match compute_residual(matrix, &x, rhs) {
        Some(r) => r,
        None => {
            return SolverResult {
                solution: x,
                iterations: 0,
                residual_history,
                converged: false,
            };
        }
    };

    let rhs_norm = norm(rhs);
    if rhs_norm < 1e-30 {
        return SolverResult {
            solution: x,
            iterations: 0,
            residual_history,
            converged: true,
        };
    }

    // Choose r̂₀ = r₀ (shadow residual)
    let r_hat = r.clone();

    let mut rho = dot(&r_hat, &r);
    let mut v = vec![0.0; n];
    let mut p = r.clone();

    let mut iter = 0;

    loop {
        let r_norm = norm(&r);
        let rel_res = r_norm / rhs_norm;
        residual_history.push(rel_res);

        if rel_res < config.tolerance {
            return SolverResult {
                solution: x,
                iterations: iter,
                residual_history,
                converged: true,
            };
        }

        if iter >= config.max_iterations {
            return SolverResult {
                solution: x,
                iterations: iter,
                residual_history,
                converged: false,
            };
        }

        // Apply preconditioner: ŷ = M⁻¹ p
        let y = apply_preconditioner(&config.preconditioner, matrix, &p);

        // v = A ŷ
        v = match matrix.spmv(&y) {
            Ok(v) => v,
            Err(_) => {
                return SolverResult {
                    solution: x,
                    iterations: iter,
                    residual_history,
                    converged: false,
                };
            }
        };

        // α = (r̂₀ᵀ r) / (r̂₀ᵀ v)
        let rhat_v = dot(&r_hat, &v);
        if rhat_v.abs() < 1e-30 {
            return SolverResult {
                solution: x,
                iterations: iter,
                residual_history,
                converged: false,
            };
        }
        let alpha = rho / rhat_v;

        // s = r - α v
        let mut s = r.clone();
        axpy(&mut s, -alpha, &v);

        // Apply preconditioner: z = M⁻¹ s
        let z = apply_preconditioner(&config.preconditioner, matrix, &s);

        // t = A z
        let t = match matrix.spmv(&z) {
            Ok(v) => v,
            Err(_) => {
                return SolverResult {
                    solution: x,
                    iterations: iter,
                    residual_history,
                    converged: false,
                };
            }
        };

        // ω = (tᵀ s) / (tᵀ t)
        let ts = dot(&t, &s);
        let tt = dot(&t, &t);
        let omega = if tt.abs() < 1e-30 { 0.0 } else { ts / tt };

        // x ← x + α ŷ + ω z
        axpy(&mut x, alpha, &y);
        axpy(&mut x, omega, &z);

        // r ← s - ω t
        r = s;
        axpy(&mut r, -omega, &t);

        // ρ_new = r̂₀ᵀ r
        let rho_new = dot(&r_hat, &r);
        if rho_new.abs() < 1e-30 {
            // Breakdown
            return SolverResult {
                solution: x,
                iterations: iter,
                residual_history,
                converged: false,
            };
        }

        let beta = (rho_new / rho) * (alpha / omega);

        // p ← r + β (p - ω v)
        let p_old = p.clone();
        for i in 0..n {
            p[i] = r[i] + beta * (p_old[i] - omega * v[i]);
        }

        rho = rho_new;
        iter += 1;
    }
}

// ---------------------------------------------------------------------------
// GMRES(m)
// ---------------------------------------------------------------------------

/// GMRES(m) — Generalised Minimal Residual method with restart.
///
/// GMRES minimises the residual norm over the Krylov subspace at each iteration.
/// After `restart` iterations the method restarts with the current approximation
/// as the new initial guess, keeping memory usage bounded.
///
/// # Arguments
///
/// * `matrix` — The coefficient matrix `A`.
/// * `rhs` — The right-hand side vector `b`.
/// * `initial_guess` — Starting vector `x₀`.
/// * `config` — Solver configuration.
/// * `restart` — Restart parameter `m` (maximum Krylov subspace dimension before
///   restart). Typical values are 30–80.
///
/// # Returns
///
/// A [`SolverResult`] with the approximate solution and convergence information.
///
/// # Author
///
/// Shiyuan
pub fn gmres(
    matrix: &SparseMatrix,
    rhs: &[f64],
    initial_guess: &[f64],
    config: &SolverConfig,
    restart: usize,
) -> SolverResult {
    let n = matrix.n;
    let mut x = initial_guess.to_vec();
    let mut residual_history = Vec::new();
    let rhs_norm = norm(rhs);

    if rhs_norm < 1e-30 {
        return SolverResult {
            solution: x,
            iterations: 0,
            residual_history,
            converged: true,
        };
    }

    let m = restart;
    let mut total_iter = 0;

    loop {
        // r = b - A x
        let r = match compute_residual(matrix, &x, rhs) {
            Some(r) => r,
            None => {
                return SolverResult {
                    solution: x,
                    iterations: total_iter,
                    residual_history,
                    converged: false,
                };
            }
        };

        let r_norm = norm(&r);
        let rel_res = r_norm / rhs_norm;

        if total_iter == 0 || residual_history.is_empty() {
            residual_history.push(rel_res);
        }

        if rel_res < config.tolerance {
            return SolverResult {
                solution: x,
                iterations: total_iter,
                residual_history,
                converged: true,
            };
        }

        if total_iter >= config.max_iterations {
            return SolverResult {
                solution: x,
                iterations: total_iter,
                residual_history,
                converged: false,
            };
        }

        // Apply preconditioner to residual: v₁ = M⁻¹ r / ‖M⁻¹ r‖
        let z = apply_preconditioner(&config.preconditioner, matrix, &r);
        let z_norm = norm(&z);
        if z_norm < 1e-30 {
            return SolverResult {
                solution: x,
                iterations: total_iter,
                residual_history,
                converged: false,
            };
        }

        // Arnoldi basis
        let mut v: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
        let mut v1 = vec![0.0; n];
        for i in 0..n {
            v1[i] = z[i] / z_norm;
        }
        v.push(v1);

        // Hessenberg matrix (stored column-major, h[j][i] = entry at row i, col j)
        let mut h: Vec<Vec<f64>> = Vec::with_capacity(m);
        // Givens rotations
        let mut cs = vec![0.0f64; m];
        let mut sn = vec![0.0f64; m];
        // Right-hand side of the least-squares problem
        let mut g = vec![0.0f64; m + 1];
        g[0] = z_norm;

        let mut j = 0;
        let mut converged_this_cycle = false;

        while j < m && total_iter < config.max_iterations {
            // w = A * v_j  (then precondition)
            let av = match matrix.spmv(&v[j]) {
                Ok(v) => v,
                Err(_) => {
                    converged_this_cycle = true;
                    break;
                }
            };
            let mut w = apply_preconditioner(&config.preconditioner, matrix, &av);

            // Modified Gram-Schmidt
            let mut h_col = vec![0.0; j + 2];
            for i in 0..=j {
                h_col[i] = dot(&v[i], &w);
                for k in 0..n {
                    w[k] -= h_col[i] * v[i][k];
                }
            }
            h_col[j + 1] = norm(&w);

            if h_col[j + 1] < 1e-30 {
                // Lucky breakdown
                converged_this_cycle = true;
                break;
            }

            // Normalise w → v_{j+1}
            let mut v_new = vec![0.0; n];
            for k in 0..n {
                v_new[k] = w[k] / h_col[j + 1];
            }
            v.push(v_new);

            // Apply previous Givens rotations to h_col
            for i in 0..j {
                let temp = cs[i] * h_col[i] + sn[i] * h_col[i + 1];
                h_col[i + 1] = -sn[i] * h_col[i] + cs[i] * h_col[i + 1];
                h_col[i] = temp;
            }

            // Compute new Givens rotation
            let a_val = h_col[j];
            let b_val = h_col[j + 1];
            let r_val = a_val.hypot(b_val);
            if r_val < 1e-30 {
                cs[j] = 1.0;
                sn[j] = 0.0;
            } else {
                cs[j] = a_val / r_val;
                sn[j] = b_val / r_val;
            }
            h_col[j] = r_val;
            h_col[j + 1] = 0.0;

            // Update g
            g[j + 1] = -sn[j] * g[j];
            g[j] = cs[j] * g[j];

            h.push(h_col);

            let rel_res = g[j + 1].abs() / rhs_norm;
            residual_history.push(rel_res);
            total_iter += 1;
            j += 1;

            if rel_res < config.tolerance {
                converged_this_cycle = true;
                break;
            }
        }

        // Solve the upper triangular system H y = g (only first j rows/cols)
        let jj = j;
        let mut y = vec![0.0f64; jj];
        if jj > 0 {
            for i in (0..jj).rev() {
                let mut sum = g[i];
                for k in (i + 1)..jj {
                    sum -= h[k][i] * y[k];
                }
                let diag = h[i][i];
                y[i] = if diag.abs() < 1e-30 { 0.0 } else { sum / diag };
            }

            // Update x ← x + V * y
            for i in 0..jj {
                axpy(&mut x, y[i], &v[i]);
            }
        }

        if converged_this_cycle {
            // Check final residual
            if let Some(r) = compute_residual(matrix, &x, rhs) {
                let rel_res = norm(&r) / rhs_norm;
                if rel_res < config.tolerance {
                    return SolverResult {
                        solution: x,
                        iterations: total_iter,
                        residual_history,
                        converged: true,
                    };
                }
            }
        }

        // If we've exhausted iterations, exit
        if total_iter >= config.max_iterations {
            return SolverResult {
                solution: x,
                iterations: total_iter,
                residual_history,
                converged: false,
            };
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a simple SPD matrix (2×2) for testing:
    ///   [4  1]
    ///   [1  3]
    fn build_spd_2x2() -> SparseMatrix {
        let mut a = SparseMatrix::new(2);
        a.add_entry(0, 0, 4.0);
        a.add_entry(0, 1, 1.0);
        a.add_entry(1, 0, 1.0);
        a.add_entry(1, 1, 3.0);
        a.finalize();
        a
    }

    /// Build a 3×3 SPD matrix:
    ///   [4  -1  0]
    ///   [-1  4  -1]
    ///   [0  -1   4]
    fn build_spd_3x3() -> SparseMatrix {
        let mut a = SparseMatrix::new(3);
        a.add_entry(0, 0, 4.0);
        a.add_entry(0, 1, -1.0);
        a.add_entry(1, 0, -1.0);
        a.add_entry(1, 1, 4.0);
        a.add_entry(1, 2, -1.0);
        a.add_entry(2, 1, -1.0);
        a.add_entry(2, 2, 4.0);
        a.finalize();
        a
    }

    /// Build a non-symmetric 3×3 matrix:
    ///   [1  2  3]
    ///   [4  5  6]
    ///   [7  8  0]
    fn build_nonsymmetric_3x3() -> SparseMatrix {
        let mut a = SparseMatrix::new(3);
        a.add_entry(0, 0, 1.0);
        a.add_entry(0, 1, 2.0);
        a.add_entry(0, 2, 3.0);
        a.add_entry(1, 0, 4.0);
        a.add_entry(1, 1, 5.0);
        a.add_entry(1, 2, 6.0);
        a.add_entry(2, 0, 7.0);
        a.add_entry(2, 1, 8.0);
        a.finalize();
        a
    }

    #[test]
    fn test_cg_spd_2x2() {
        let a = build_spd_2x2();
        let b = vec![1.0, 2.0];
        let x0 = vec![0.0, 0.0];
        let config = SolverConfig {
            max_iterations: 100,
            tolerance: 1e-12,
            preconditioner: PreconditionerType::None,
        };

        let result = conjugate_gradient(&a, &b, &x0, &config);
        assert!(result.converged, "CG should converge on SPD system");

        // Exact solution: [1/11, 7/11]
        let expected = vec![1.0 / 11.0, 7.0 / 11.0];
        for i in 0..2 {
            assert!(
                (result.solution[i] - expected[i]).abs() < 1e-10,
                "Solution component {} mismatch: got {}, expected {}",
                i,
                result.solution[i],
                expected[i]
            );
        }
    }

    #[test]
    fn test_cg_spd_3x3() {
        let a = build_spd_3x3();
        // Solve A x = b where b = A * [1, 2, 3]
        let expected = vec![1.0, 2.0, 3.0];
        let b = a.spmv(&expected).expect("spmv should work on finalized matrix");
        let x0 = vec![0.0, 0.0, 0.0];
        let config = SolverConfig {
            max_iterations: 100,
            tolerance: 1e-12,
            preconditioner: PreconditionerType::None,
        };

        let result = conjugate_gradient(&a, &b, &x0, &config);
        assert!(result.converged, "CG should converge on SPD system");

        for i in 0..3 {
            assert!(
                (result.solution[i] - expected[i]).abs() < 1e-10,
                "Solution component {} mismatch: got {}, expected {}",
                i,
                result.solution[i],
                expected[i]
            );
        }
    }

    #[test]
    fn test_bicgstab_nonsymmetric_3x3() {
        let a = build_nonsymmetric_3x3();
        // Solve A x = b where b = A * [1, 1, 1]
        let expected = vec![1.0, 1.0, 1.0];
        let b = a.spmv(&expected).expect("spmv should work");
        let x0 = vec![0.0, 0.0, 0.0];
        let config = SolverConfig {
            max_iterations: 100,
            tolerance: 1e-12,
            preconditioner: PreconditionerType::None,
        };

        let result = bicgstab(&a, &b, &x0, &config);
        assert!(result.converged, "BiCGSTAB should converge on non-symmetric system");

        for i in 0..3 {
            assert!(
                (result.solution[i] - expected[i]).abs() < 1e-8,
                "Solution component {} mismatch: got {}, expected {}",
                i,
                result.solution[i],
                expected[i]
            );
        }
    }

    #[test]
    fn test_gmres_nonsymmetric_3x3() {
        let a = build_nonsymmetric_3x3();
        let expected = vec![1.0, 1.0, 1.0];
        let b = a.spmv(&expected).expect("spmv should work");
        let x0 = vec![0.0, 0.0, 0.0];
        let config = SolverConfig {
            max_iterations: 100,
            tolerance: 1e-12,
            preconditioner: PreconditionerType::None,
        };

        let result = gmres(&a, &b, &x0, &config, 30);
        assert!(result.converged, "GMRES should converge on non-symmetric system");

        for i in 0..3 {
            assert!(
                (result.solution[i] - expected[i]).abs() < 1e-8,
                "Solution component {} mismatch: got {}, expected {}",
                i,
                result.solution[i],
                expected[i]
            );
        }
    }

    #[test]
    fn test_cg_with_ilu0_preconditioner() {
        let a = build_spd_3x3();
        let expected = vec![1.0, 2.0, 3.0];
        let b = a.spmv(&expected).expect("spmv should work");
        let x0 = vec![0.0, 0.0, 0.0];
        let config = SolverConfig {
            max_iterations: 100,
            tolerance: 1e-12,
            preconditioner: PreconditionerType::ILU0,
        };

        let result = conjugate_gradient(&a, &b, &x0, &config);
        assert!(result.converged, "CG with ILU0 should converge on SPD system");

        for i in 0..3 {
            assert!(
                (result.solution[i] - expected[i]).abs() < 1e-8,
                "Solution component {} mismatch: got {}, expected {}",
                i,
                result.solution[i],
                expected[i]
            );
        }
    }

    #[test]
    fn test_ilu0_preconditioner_solve() {
        let a = build_spd_3x3();
        let prec = ILU0Preconditioner::new(&a);

        // Test that M⁻¹ * (A * e) ≈ e where e = [1,1,1]
        let e = vec![1.0, 1.0, 1.0];
        let ae = a.spmv(&e).expect("spmv should work");
        let x = prec.solve(&ae);

        for i in 0..3 {
            assert!(
                (x[i] - e[i]).abs() < 1e-8,
                "ILU0 solve component {} mismatch: got {}, expected {}",
                i,
                x[i],
                e[i]
            );
        }
    }

    #[test]
    fn test_cg_zero_rhs() {
        let a = build_spd_2x2();
        let b = vec![0.0, 0.0];
        let x0 = vec![5.0, 3.0];
        let config = SolverConfig::default();

        let result = conjugate_gradient(&a, &b, &x0, &config);
        assert!(result.converged, "CG with zero RHS should converge immediately");
        assert_eq!(result.iterations, 0);
    }

    #[test]
    fn test_residual_history_decreases() {
        let a = build_spd_3x3();
        let expected = vec![1.0, 2.0, 3.0];
        let b = a.spmv(&expected).expect("spmv should work");
        let x0 = vec![0.0, 0.0, 0.0];
        let config = SolverConfig {
            max_iterations: 100,
            tolerance: 1e-12,
            preconditioner: PreconditionerType::None,
        };

        let result = conjugate_gradient(&a, &b, &x0, &config);
        assert!(result.converged);

        // Residual should generally decrease
        for i in 1..result.residual_history.len() {
            assert!(
                result.residual_history[i] <= result.residual_history[i - 1] * 1.1,
                "Residual should decrease: iter {} res {} > prev {}",
                i,
                result.residual_history[i],
                result.residual_history[i - 1]
            );
        }
    }
}
