//! Solver module for SyFluid CFD software.
//!
//! This module provides iterative linear solvers and CFD solution algorithms:
//!
//! - [`linear_solver`] — Iterative Krylov-subspace solvers (CG, BiCGSTAB, GMRES)
//!   and ILU0 preconditioning.
//! - [`simple`] — SIMPLE algorithm for pressure-velocity coupling in incompressible
//!   flow.
//! - [`density_based`] — Density-based solver for compressible flow (Ma > 0.3)
//!   using Roe approximate Riemann solver, MUSCL reconstruction, and explicit/implicit
//!   time marching.
//! - [`energy`] — Energy equation solver for coupled heat transfer.
//! - [`multiphase`] — VOF (Volume of Fluid) solver for two-phase immiscible flow.
//! - [`timestep`] — Adaptive time stepping based on CFL condition.
//!
//! # Author
//!
//! Shiyuan

pub mod density_based;
pub mod energy;
pub mod linear_solver;
pub mod multiphase;
pub mod piso;
pub mod reaction;
pub mod simple;
pub mod timestep;

pub use density_based::{
    ausm_flux, ConservativeState, DensityBasedConfig, DensityBasedResult, DensityBasedSolver,
    DensityResiduals, DensitySolverError, euler_flux, roe_flux, SpatialScheme, TimeMarching,
};
pub use energy::{EnergyConfig, EnergyResult, EnergySolver};
pub use linear_solver::{
    bicgstab, conjugate_gradient, gmres, par_spmv, ILU0Preconditioner, ParallelILU0Preconditioner,
    PreconditionerType, SolverConfig, SolverResult,
};
pub use multiphase::{PhaseProperties, VofConfig, VofResult, VofSolver};
pub use piso::{PisoConfig, PisoIterationResult, PisoResult, PisoSolver};
pub use reaction::{
    Reaction, ReactionConfig, ReactionResult, ReactionSolver, Species,
};
pub use simple::{
    compute_residuals_parallel, IterationResult, par_field_add, par_field_norm, par_field_scale,
    Residuals, SimpleConfig, SimpleResult, SimpleSolver, SolverError,
};
pub use timestep::AdaptiveTimeStepper;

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
