//! Parallel computation module for SyFluid.
//!
//! Provides mesh partitioning for domain decomposition and
//! Rayon-based parallel field operations.
//!
//! # Module structure
//!
//! - [`partition`] — BFS-based greedy graph partitioning for mesh decomposition.
//! - [`comm`]      — Parallel field operations using Rayon.
//!
//! # Author
//!
//! Shiyuan

pub mod comm;
pub mod partition;

pub use comm::{par_cell_iter, parallel_field_add, parallel_field_scale, parallel_residual_norm};
pub use partition::{partition_mesh, Partition};
