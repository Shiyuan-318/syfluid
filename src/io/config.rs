//! TOML configuration file parsing for SyFluid case setup.
//!
//! Reads case definition files that specify solver settings, material properties,
//! boundary conditions, turbulence models, and output preferences.
//!
//! # Example TOML
//!
//! ```toml
//! [case]
//! name = "cavity"
//! dimension = 3
//! mesh_file = "cavity.msh"
//!
//! [solver]
//! type = "simple"
//! scheme = "SIMPLEC"
//! space_discretization = "second-order-upwind"
//! time_discretization = "steady"
//! max_iterations = 1000
//! convergence_criteria = 1e-6
//!
//! [material]
//! type = "constant"
//! temperature = 300.0
//! pressure = 101325.0
//!
//! [output]
//! format = "vtu"
//! interval = 100
//! monitor_points = [[0.5, 0.5, 0.5]]
//! ```
//!
//! # Author
//! Shiyuan

use serde::Deserialize;
use std::path::Path;
use thiserror::Error;

/// Errors that can occur during configuration parsing.
#[derive(Error, Debug)]
pub enum ConfigError {
    /// The configuration file could not be read from disk.
    #[error("failed to read config file: {0}")]
    Io(#[from] std::io::Error),

    /// The TOML content could not be parsed.
    #[error("failed to parse TOML: {0}")]
    Parse(#[from] toml::de::Error),

    /// A required field is missing or has an invalid value.
    #[error("validation error: {0}")]
    Validation(String),
}

/// Top-level configuration structure representing an entire CFD case.
///
/// Deserialized from a TOML file that defines the simulation setup.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct CaseConfig {
    /// General case information (name, dimension, mesh file).
    pub case: CaseInfo,
    /// Solver algorithm and discretization settings.
    pub solver: SolverConfig,
    /// Material (fluid) properties.
    pub material: MaterialConfig,
    /// Optional turbulence model configuration.
    pub turbulence: Option<TurbulenceConfig>,
    /// Boundary condition definitions.
    ///
    /// If omitted in the TOML file, defaults to an empty list. Boundary
    /// conditions can also be set programmatically after parsing.
    #[serde(default)]
    pub boundary: Vec<BoundaryConfig>,
    /// Output format and frequency settings.
    pub output: OutputConfig,
}

/// General case metadata.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct CaseInfo {
    /// Descriptive name of the simulation case.
    pub name: String,
    /// Spatial dimensionality (2 or 3).
    pub dimension: usize,
    /// Path to the mesh file (e.g. Gmsh `.msh`, OpenFOAM `polyMesh`).
    pub mesh_file: String,
}

/// Solver algorithm and discretization parameters.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct SolverConfig {
    /// Solver algorithm type (e.g. `"simple"`, `"piso"`, `"coupled"`).
    #[serde(rename = "type")]
    pub solver_type: String,
    /// Pressure-velocity coupling scheme (e.g. `"SIMPLE"`, `"SIMPLEC"`, `"PIMPLE"`).
    pub scheme: String,
    /// Spatial discretization scheme (e.g. `"first-order-upwind"`, `"second-order-upwind"`).
    pub space_discretization: String,
    /// Temporal discretization scheme (e.g. `"steady"`, `"euler"`, `"crank-nicolson"`).
    pub time_discretization: String,
    /// Maximum number of outer iterations per time step.
    pub max_iterations: usize,
    /// Residual convergence threshold for terminating iterations.
    pub convergence_criteria: f64,
}

/// Material (fluid) property specification.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct MaterialConfig {
    /// Material model type (e.g. `"constant"`, `"ideal-gas"`, `"polynomial"`).
    #[serde(rename = "type")]
    pub material_type: String,
    /// Reference temperature [K].
    pub temperature: f64,
    /// Reference pressure [Pa].
    pub pressure: f64,
}

/// Turbulence model configuration.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct TurbulenceConfig {
    /// Turbulence model name (e.g. `"k-epsilon"`, `"k-omega-sst"`, `"spalart-allmaras"`).
    pub model: String,
    /// Turbulence intensity at inlet boundaries (fraction, e.g. 0.05 for 5%).
    pub intensity: f64,
    /// Ratio of turbulent to laminar viscosity.
    pub viscosity_ratio: f64,
}

/// Boundary condition definition for a named patch.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct BoundaryConfig {
    /// Name of the boundary patch (must match mesh patch names).
    pub name: String,
    /// Boundary condition type (e.g. `"inlet"`, `"outlet"`, `"wall"`, `"symmetry"`).
    #[serde(rename = "type")]
    pub bc_type: String,
    /// Prescribed velocity vector [m/s] (used for inlet/velocity-inlet).
    pub velocity: Option<[f64; 3]>,
    /// Prescribed pressure [Pa] (used for outlet/pressure-outlet).
    pub pressure: Option<f64>,
    /// Turbulence intensity at this boundary (overrides global if set).
    pub turbulence_intensity: Option<f64>,
    /// Turbulence length scale [m] at this boundary.
    pub turbulence_length_scale: Option<f64>,
    /// Wall motion type (e.g. `"stationary"`, `"moving"`, `"slip"`).
    pub motion: Option<String>,
}

/// Output format and frequency configuration.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct OutputConfig {
    /// Output file format (e.g. `"vtu"`, `"vtk"`, `"ensight"`).
    pub format: String,
    /// Number of iterations between field output writes.
    pub interval: usize,
    /// Optional probe/monitor point coordinates for time-series extraction.
    pub monitor_points: Option<Vec<[f64; 3]>>,
}

impl CaseConfig {
    /// Parse a case configuration from a file on disk.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Io`] if the file cannot be read,
    /// [`ConfigError::Parse`] if the TOML is malformed, or
    /// [`ConfigError::Validation`] if required fields are missing or invalid.
    pub fn from_file(path: &Path) -> Result<CaseConfig, ConfigError> {
        let content = std::fs::read_to_string(path)?;
        Self::from_str(&content)
    }

    /// Parse a case configuration from a TOML string.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Parse`] if the TOML is malformed or
    /// [`ConfigError::Validation`] if required fields are missing or invalid.
    pub fn from_str(content: &str) -> Result<CaseConfig, ConfigError> {
        let config: CaseConfig = toml::from_str(content)?;
        config.validate()?;
        Ok(config)
    }

    /// Validate the parsed configuration for semantic correctness.
    fn validate(&self) -> Result<(), ConfigError> {
        if self.case.dimension != 2 && self.case.dimension != 3 {
            return Err(ConfigError::Validation(format!(
                "dimension must be 2 or 3, got {}",
                self.case.dimension
            )));
        }
        if self.solver.max_iterations == 0 {
            return Err(ConfigError::Validation(
                "max_iterations must be greater than 0".to_string(),
            ));
        }
        if self.solver.convergence_criteria <= 0.0 {
            return Err(ConfigError::Validation(
                "convergence_criteria must be positive".to_string(),
            ));
        }
        if self.output.interval == 0 {
            return Err(ConfigError::Validation(
                "output interval must be greater than 0".to_string(),
            ));
        }
        if let Some(ref turb) = self.turbulence {
            if turb.intensity < 0.0 {
                return Err(ConfigError::Validation(
                    "turbulence intensity must be non-negative".to_string(),
                ));
            }
            if turb.viscosity_ratio < 0.0 {
                return Err(ConfigError::Validation(
                    "turbulence viscosity_ratio must be non-negative".to_string(),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_toml() -> &'static str {
        r#"
[case]
name = "cavity"
dimension = 3
mesh_file = "cavity.msh"

[solver]
type = "simple"
scheme = "SIMPLEC"
space_discretization = "second-order-upwind"
time_discretization = "steady"
max_iterations = 1000
convergence_criteria = 1e-6

[material]
type = "constant"
temperature = 300.0
pressure = 101325.0

[[boundary]]
name = "inlet"
type = "inlet"
velocity = [1.0, 0.0, 0.0]
turbulence_intensity = 0.05
turbulence_length_scale = 0.01

[[boundary]]
name = "outlet"
type = "outlet"
pressure = 0.0

[[boundary]]
name = "walls"
type = "wall"
motion = "stationary"

[output]
format = "vtu"
interval = 100
monitor_points = [[0.5, 0.5, 0.5]]
"#
    }

    #[test]
    fn parse_valid_config() {
        let config = CaseConfig::from_str(valid_toml()).expect("parsing should succeed");
        assert_eq!(config.case.name, "cavity");
        assert_eq!(config.case.dimension, 3);
        assert_eq!(config.case.mesh_file, "cavity.msh");
        assert_eq!(config.solver.solver_type, "simple");
        assert_eq!(config.solver.scheme, "SIMPLEC");
        assert_eq!(config.solver.max_iterations, 1000);
        assert!((config.solver.convergence_criteria - 1e-6).abs() < f64::EPSILON);
        assert_eq!(config.material.material_type, "constant");
        assert!((config.material.temperature - 300.0).abs() < f64::EPSILON);
        assert!((config.material.pressure - 101325.0).abs() < f64::EPSILON);
        assert!(config.turbulence.is_none());
        assert_eq!(config.boundary.len(), 3);
        assert_eq!(config.boundary[0].name, "inlet");
        assert_eq!(config.boundary[0].bc_type, "inlet");
        assert_eq!(config.boundary[0].velocity, Some([1.0, 0.0, 0.0]));
        assert_eq!(config.boundary[1].pressure, Some(0.0));
        assert_eq!(config.boundary[2].motion, Some("stationary".to_string()));
        assert_eq!(config.output.format, "vtu");
        assert_eq!(config.output.interval, 100);
        assert_eq!(
            config.output.monitor_points,
            Some(vec![[0.5, 0.5, 0.5]])
        );
    }

    #[test]
    fn parse_config_with_turbulence() {
        let toml = r#"
[case]
name = "pipe"
dimension = 3
mesh_file = "pipe.msh"

[solver]
type = "simple"
scheme = "SIMPLE"
space_discretization = "first-order-upwind"
time_discretization = "steady"
max_iterations = 500
convergence_criteria = 1e-5

[material]
type = "constant"
temperature = 293.0
pressure = 101325.0

[turbulence]
model = "k-omega-sst"
intensity = 0.05
viscosity_ratio = 10.0

[[boundary]]
name = "inlet"
type = "inlet"
velocity = [10.0, 0.0, 0.0]

[output]
format = "vtu"
interval = 50
"#;
        let config = CaseConfig::from_str(toml).expect("parsing should succeed");
        let turb = config.turbulence.expect("turbulence should be present");
        assert_eq!(turb.model, "k-omega-sst");
        assert!((turb.intensity - 0.05).abs() < f64::EPSILON);
        assert!((turb.viscosity_ratio - 10.0).abs() < f64::EPSILON);
    }

    #[test]
    fn reject_invalid_dimension() {
        let toml = r#"
[case]
name = "bad"
dimension = 4
mesh_file = "bad.msh"

[solver]
type = "simple"
scheme = "SIMPLE"
space_discretization = "first-order-upwind"
time_discretization = "steady"
max_iterations = 100
convergence_criteria = 1e-4

[material]
type = "constant"
temperature = 300.0
pressure = 101325.0

[output]
format = "vtu"
interval = 10
"#;
        let result = CaseConfig::from_str(toml);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(err, ConfigError::Validation(_)));
        assert!(err.to_string().contains("dimension"));
    }

    #[test]
    fn reject_zero_max_iterations() {
        let toml = r#"
[case]
name = "bad"
dimension = 3
mesh_file = "bad.msh"

[solver]
type = "simple"
scheme = "SIMPLE"
space_discretization = "first-order-upwind"
time_discretization = "steady"
max_iterations = 0
convergence_criteria = 1e-4

[material]
type = "constant"
temperature = 300.0
pressure = 101325.0

[output]
format = "vtu"
interval = 10
"#;
        let result = CaseConfig::from_str(toml);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(err, ConfigError::Validation(_)));
        assert!(err.to_string().contains("max_iterations"));
    }

    #[test]
    fn reject_negative_convergence() {
        let toml = r#"
[case]
name = "bad"
dimension = 3
mesh_file = "bad.msh"

[solver]
type = "simple"
scheme = "SIMPLE"
space_discretization = "first-order-upwind"
time_discretization = "steady"
max_iterations = 100
convergence_criteria = -1e-4

[material]
type = "constant"
temperature = 300.0
pressure = 101325.0

[output]
format = "vtu"
interval = 10
"#;
        let result = CaseConfig::from_str(toml);
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), ConfigError::Validation(_)));
    }

    #[test]
    fn reject_zero_output_interval() {
        let toml = r#"
[case]
name = "bad"
dimension = 3
mesh_file = "bad.msh"

[solver]
type = "simple"
scheme = "SIMPLE"
space_discretization = "first-order-upwind"
time_discretization = "steady"
max_iterations = 100
convergence_criteria = 1e-4

[material]
type = "constant"
temperature = 300.0
pressure = 101325.0

[output]
format = "vtu"
interval = 0
"#;
        let result = CaseConfig::from_str(toml);
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), ConfigError::Validation(_)));
    }

    #[test]
    fn reject_negative_turbulence_intensity() {
        let toml = r#"
[case]
name = "bad"
dimension = 3
mesh_file = "bad.msh"

[solver]
type = "simple"
scheme = "SIMPLE"
space_discretization = "first-order-upwind"
time_discretization = "steady"
max_iterations = 100
convergence_criteria = 1e-4

[material]
type = "constant"
temperature = 300.0
pressure = 101325.0

[turbulence]
model = "k-epsilon"
intensity = -0.1
viscosity_ratio = 10.0

[output]
format = "vtu"
interval = 10
"#;
        let result = CaseConfig::from_str(toml);
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), ConfigError::Validation(_)));
    }

    #[test]
    fn reject_malformed_toml() {
        let toml = "this is not valid toml {{{}}";
        let result = CaseConfig::from_str(toml);
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), ConfigError::Parse(_)));
    }

    #[test]
    fn from_file_nonexistent() {
        let path = Path::new("/nonexistent/path/config.toml");
        let result = CaseConfig::from_file(path);
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), ConfigError::Io(_)));
    }

    #[test]
    fn from_file_valid() {
        let dir = tempfile::tempdir().expect("tempdir creation");
        let file_path = dir.path().join("case.toml");
        std::fs::write(&file_path, valid_toml()).expect("write temp config");
        let config = CaseConfig::from_file(&file_path).expect("parsing should succeed");
        assert_eq!(config.case.name, "cavity");
    }

    #[test]
    fn boundary_optional_fields_default_to_none() {
        let toml = r#"
[case]
name = "minimal"
dimension = 2
mesh_file = "min.msh"

[solver]
type = "simple"
scheme = "SIMPLE"
space_discretization = "first-order-upwind"
time_discretization = "steady"
max_iterations = 100
convergence_criteria = 1e-4

[material]
type = "constant"
temperature = 300.0
pressure = 101325.0

[[boundary]]
name = "wall"
type = "wall"

[output]
format = "vtk"
interval = 10
"#;
        let config = CaseConfig::from_str(toml).expect("parsing should succeed");
        let bc = &config.boundary[0];
        assert_eq!(bc.name, "wall");
        assert_eq!(bc.bc_type, "wall");
        assert!(bc.velocity.is_none());
        assert!(bc.pressure.is_none());
        assert!(bc.turbulence_intensity.is_none());
        assert!(bc.turbulence_length_scale.is_none());
        assert!(bc.motion.is_none());
    }

    #[test]
    fn output_monitor_points_optional() {
        let toml = r#"
[case]
name = "no-monitors"
dimension = 3
mesh_file = "nm.msh"

[solver]
type = "simple"
scheme = "SIMPLE"
space_discretization = "first-order-upwind"
time_discretization = "steady"
max_iterations = 100
convergence_criteria = 1e-4

[material]
type = "constant"
temperature = 300.0
pressure = 101325.0

[output]
format = "vtu"
interval = 10
"#;
        let config = CaseConfig::from_str(toml).expect("parsing should succeed");
        assert!(config.output.monitor_points.is_none());
    }
}
