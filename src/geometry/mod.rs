// Copyright (c) 2026 Shiyuan. All rights reserved.
// SPDX-License-Identifier: MIT

//! Geometry primitives for SyFluid CFD simulations.
//!
//! This module provides fundamental geometric types used throughout the
//! SyFluid computational-fluid-dynamics framework:
//!
//! - **[`vector`]** — 3D vector and point types ([`Vector3D`], [`Point3D`])
//!   with arithmetic operators, dot/cross products, norm, and normalization.
//! - **[`tensor`]** — Symmetric 3×3 tensor type ([`Tensor3D`]) with
//!   double-dot product, trace, determinant, deviatoric/hydrostatic
//!   decomposition, and matrix-vector multiplication.

pub mod tensor;
pub mod vector;

// Re-export the primary types for convenience.
pub use tensor::Tensor3D;
pub use vector::{Point3D, Vector3D, VectorError};
