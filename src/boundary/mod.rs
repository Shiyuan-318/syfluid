//! Boundary condition module for SyFluid CFD software.
//!
//! This module provides boundary condition types, data structures, and
//! application logic for enforcing boundary conditions on fields and
//! linear systems in finite-volume CFD simulations.
//!
//! # Module Structure
//!
//! - [`condition`] — Boundary condition type definitions and the
//!   [`BoundaryManager`] that stores all patch conditions.
//! - [`apply`]      — Routines to apply boundary conditions to scalar
//!   and vector fields, and to modify linear system rows for boundary
//!   cells.
//!
//! # Overview
//!
//! Every boundary face in the mesh belongs to a named [`BoundaryPatch`]
//! (defined in [`crate::mesh`]). The [`BoundaryManager`] maps each patch
//! name to a [`BoundaryCondition`] variant that specifies the physical
//! constraint (e.g. fixed velocity, zero gradient, wall). The `apply`
//! submodule then enforces these constraints by modifying field values
//! at boundary faces and by adjusting rows of the discretized linear
//! system.
//!
//! # Author
//!
//! Shiyuan

pub mod apply;
pub mod condition;

pub use apply::EquationType;
pub use condition::{
    BCType, BoundaryCondition, BoundaryError, BoundaryManager, EmptyBC, FarFieldBC, OutflowBC,
    PatchBC, PressureOutletBC, SymmetryBC, VelocityInletBC, WallBC,
};
