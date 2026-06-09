//! Material module for SyFluid CFD solver.
//!
//! Provides fluid type definitions, thermophysical property models, and
//! temperature-dependent property evaluation for CFD simulations.
//!
//! # Submodules
//!
//! - [`fluid`] — Fluid type definitions and property storage
//! - [`property`] — Temperature-dependent property models (Sutherland's law,
//!   polynomial fits, ideal gas EOS, Boussinesq approximation)
//!
//! Author: Shiyuan

pub mod fluid;
pub mod property;

pub use fluid::{Fluid, FluidType};
pub use property::{boussinesq_buoyancy, polynomial_evaluate, IdealGas, PropertyError};
