//! Discretization module for SyFluid CFD solver.
//!
//! This module implements the Finite Volume Method (FVM) discretization
//! framework, providing field types, sparse linear algebra, gradient
//! computation, flux evaluation, and convection/diffusion schemes.
//!
//! # Module Structure
//!
//! - [`fvm`]        — Core FVM types: scalar/vector fields, sparse matrix, linear system
//! - [`gradient`]   — Green-Gauss and Least Squares gradient reconstruction
//! - [`flux`]       — Face flux computation and Rhie-Chow interpolation
//! - [`convection`] — Convection discretization schemes (upwind, second-order upwind)
//! - [`diffusion`]  — Diffusion (Laplacian) discretization
//!
//! # Author
//!
//! Shiyuan

pub mod convection;
pub mod diffusion;
pub mod flux;
pub mod fvm;
pub mod gradient;

pub use convection::{par_second_order_upwind_convection, par_upwind_convection, second_order_upwind_convection, upwind_convection};
pub use diffusion::{diffusion_term, par_diffusion_term};
pub use flux::{compute_face_mass_flux, rhie_chow_interpolation};
pub use fvm::{LinearSystem, ScalarField, SparseMatrix, VectorField};
pub use gradient::{green_gauss_gradient, green_gauss_gradient_vector, par_green_gauss_gradient};

use thiserror::Error;

/// Errors that can occur during discretization.
#[derive(Error, Debug)]
pub enum DiscretizationError {
    /// The mesh has no cells.
    #[error("mesh has no cells")]
    EmptyMesh,

    /// A field's length does not match the number of cells.
    #[error("field length mismatch: expected {expected} values, got {actual}")]
    FieldSizeMismatch {
        /// Expected number of values.
        expected: usize,
        /// Actual number of values.
        actual: usize,
    },

    /// An invalid cell index was encountered.
    #[error("invalid cell index: {index} (mesh has {n_cells} cells)")]
    InvalidCellIndex {
        /// The invalid index.
        index: usize,
        /// Number of cells in the mesh.
        n_cells: usize,
    },

    /// An invalid face index was encountered.
    #[error("invalid face index: {index} (mesh has {n_faces} faces)")]
    InvalidFaceIndex {
        /// The invalid index.
        index: usize,
        /// Number of faces in the mesh.
        n_faces: usize,
    },

    /// The sparse matrix has not been finalized before use.
    #[error("sparse matrix has not been finalized")]
    MatrixNotFinalized,

    /// A zero or negative cell volume was detected.
    #[error("cell {index} has non-positive volume: {volume}")]
    NonPositiveVolume {
        /// Cell index.
        index: usize,
        /// The invalid volume.
        volume: f64,
    },

    /// A zero face area was detected where non-zero is required.
    #[error("face {index} has zero area")]
    ZeroFaceArea {
        /// Face index.
        index: usize,
    },

    /// The linear system is singular or ill-conditioned.
    #[error("linear system is singular: {detail}")]
    SingularSystem {
        /// Description of the issue.
        detail: String,
    },
}
