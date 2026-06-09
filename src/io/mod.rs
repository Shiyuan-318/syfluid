//! I/O module for SyFluid CFD software.
//!
//! Provides file input/output capabilities including:
//! - VTK unstructured grid output (`.vtu` / `.pvd`) for visualization
//! - CSV output for probe and monitor point data
//! - TOML configuration file parsing for case setup
//!
//! # Author
//! Shiyuan

pub mod config;
pub mod csv;
pub mod vtk;

pub use config::{BoundaryConfig, CaseConfig, CaseInfo, ConfigError, MaterialConfig, OutputConfig, SolverConfig, TurbulenceConfig};
pub use csv::{CsvError, CsvWriter};
pub use vtk::{FieldData, VtkError};
