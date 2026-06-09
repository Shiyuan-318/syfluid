//! Post-processing module for SyFluid.
//!
//! Provides force/moment computation on boundary patches and
//! probe/monitor point interpolation for field monitoring.
//!
//! # Module structure
//!
//! - [`forces`] — Pressure and viscous force/moment computation on boundary patches.
//! - [`probes`] — Probe/monitor point interpolation for field monitoring.
//!
//! # Author
//!
//! Shiyuan

pub mod forces;
pub mod probes;

pub use forces::{compute_forces, ForceResult};
pub use probes::{find_nearest_cell, Probe};
