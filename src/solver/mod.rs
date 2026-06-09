//! Solver module for SyFluid CFD software.
//!
//! This module provides iterative linear solvers and the SIMPLE (Semi-Implicit
//! Method for Pressure-Linked Equations) algorithm for incompressible Navier-Stokes
//! simulations.
//!
//! # Module Structure
//!
//! - [`linear_solver`] — Iterative Krylov-subspace solvers (CG, BiCGSTAB, GMRES)
//!   and ILU0 preconditioning.
//! - [`simple`] — SIMPLE algorithm for pressure-velocity coupling in incompressible
//!   flow.
//!
//! # Author
//!
//! Shiyuan

pub mod linear_solver;
pub mod simple;

pub use linear_solver::{
    bicgstab, conjugate_gradient, gmres, ILU0Preconditioner, PreconditionerType, SolverConfig,
    SolverResult,
};
pub use simple::{
    IterationResult, Residuals, SimpleConfig, SimpleResult, SimpleSolver, SolverError,
};

use crate::discretization::SparseMatrix;

/// Trait for linear system solvers.
///
/// Any type implementing `Solver` can be used to solve a linear system `Ax = b`
/// where `A` is a sparse matrix in CSR format.
///
/// # Example
///
/// ```ignore
/// use syfluid::solver::Solver;
///
/// let result = my_solver.solve(&matrix, &rhs)?;
/// ```
pub trait Solver: Send + Sync {
    /// Solve the linear system `Ax = b`.
    ///
    /// # Arguments
    ///
    /// * `matrix` — The coefficient matrix `A` in CSR format.
    /// * `rhs` — The right-hand side vector `b`.
    /// * `initial_guess` — Starting vector for the iterative solver.
    ///
    /// # Errors
    ///
    /// Returns a [`SolverError`] if the solver fails to converge or encounters
    /// a dimension mismatch.
    fn solve(
        &self,
        matrix: &SparseMatrix,
        rhs: &[f64],
        initial_guess: &[f64],
    ) -> Result<SolverResult, SolverError>;
}
