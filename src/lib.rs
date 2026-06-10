//! SyFluid - Industrial-grade Computational Fluid Dynamics (CFD) software.
//!
//! SyFluid is a from-scratch CFD solver built in Rust, using the Finite Volume
//! Method (FVM) for spatial discretization. It supports 2D/3D steady and transient
//! simulations with a complete pre-processing, solving, and post-processing pipeline.
//!
//! # Core Features
//!
//! - **Pressure-based solver**: SIMPLE, SIMPLEC, PISO algorithms
//! - **Density-based solver**: Roe/FVS schemes for compressible flow
//! - **Turbulence models**: Spalart-Allmaras, k-epsilon, k-omega SST, LES
//! - **Multi-physics**: Energy equation, VOF multiphase, scalar transport
//! - **Mesh support**: Unstructured tetrahedral/hexahedral/polyhedral meshes via Gmsh
//! - **Output**: VTK format compatible with ParaView
//!
//! # Module Organization
//!
//! - [`geometry`] — Vector and tensor operations
//! - [`mesh`] — Mesh data structures and Gmsh reader
//! - [`material`] — Fluid properties and equation of state
//! - [`discretization`] — FVM discretization (gradient, convection, diffusion)
//! - [`solver`] — Linear solvers and SIMPLE algorithm
//! - [`turbulence`] — Turbulence model interface and implementations
//! - [`boundary`] — Boundary condition types and application
//! - [`io`] — VTK output, CSV, and TOML configuration
//! - [`parallel`] — Rayon-based parallel operations
//! - [`postprocess`] — Force computation and probe sampling
//!
//! Author: Shiyuan

pub mod boundary;
pub mod discretization;
pub mod geometry;
pub mod gui;
pub mod io;
pub mod material;
pub mod mesh;
pub mod parallel;
pub mod postprocess;
pub mod solver;
pub mod turbulence;

/// The version of SyFluid
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
