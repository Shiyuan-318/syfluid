//! Boundary condition type definitions and management.
//!
//! This module defines the boundary condition types used in SyFluid CFD
//! simulations and the [`BoundaryManager`] that stores all patch-level
//! conditions for a case.
//!
//! # Boundary Condition Types
//!
//! Each physical boundary condition is represented by a dedicated struct
//! (e.g. [`VelocityInletBC`], [`WallBC`]) that carries the parameters
//! needed to enforce the condition. These are unified under the
//! [`BoundaryCondition`] enum.
//!
//! The [`BCType`] enum provides a serializable classification tag that
//! can be used in configuration files.
//!
//! # Patch-Level Organization
//!
//! A [`PatchBC`] associates a boundary condition with a named mesh patch.
//! The [`BoundaryManager`] holds the full collection of [`PatchBC`]
//! entries for a simulation case.
//!
//! # Author
//!
//! Shiyuan

use serde::{Deserialize, Serialize};
use thiserror::Error;

// ---------------------------------------------------------------------------
// BCType — serializable classification tag
// ---------------------------------------------------------------------------

/// Classification tag for boundary condition types.
///
/// This enum is used in configuration files and case setup to identify
/// the type of boundary condition applied to a patch. It derives
/// [`Serialize`] and [`Deserialize`] so it can be read from / written to
/// JSON, TOML, or other serde-supported formats.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BCType {
    /// Fixed velocity inlet.
    VelocityInlet,
    /// Fixed pressure outlet.
    PressureOutlet,
    /// Wall (no-slip or moving wall).
    Wall,
    /// Symmetry plane.
    Symmetry,
    /// Periodic boundary.
    Periodic,
    /// Zero-gradient outflow.
    Outflow,
    /// Far-field / free-stream boundary.
    FarField,
    /// Empty boundary (for 2D front/back faces).
    Empty,
}

// ---------------------------------------------------------------------------
// Individual boundary condition structs
// ---------------------------------------------------------------------------

/// Velocity inlet boundary condition.
///
/// Specifies a fixed velocity vector at the inlet along with turbulence
/// parameters for RANS simulations.
#[derive(Debug, Clone)]
pub struct VelocityInletBC {
    /// Prescribed velocity vector `[vx, vy, vz]`.
    pub velocity: [f64; 3],
    /// Turbulence intensity (fraction, e.g. 0.05 for 5%).
    pub turbulence_intensity: f64,
    /// Turbulence length scale (meters).
    pub turbulence_length_scale: f64,
}

/// Pressure outlet boundary condition.
///
/// Specifies a gauge pressure at the outlet. Optionally suppresses
/// reverse flow by extrapolating interior values when backflow occurs.
#[derive(Debug, Clone)]
pub struct PressureOutletBC {
    /// Gauge pressure relative to the reference pressure (Pa).
    pub gauge_pressure: f64,
    /// Whether to suppress backflow by extrapolating from interior.
    pub backflow_suppression: bool,
}

/// Wall boundary condition.
///
/// Supports both stationary no-slip walls and moving walls. Roughness
/// height can be specified for wall-function turbulence models.
#[derive(Debug, Clone)]
pub struct WallBC {
    /// Wall velocity `[vx, vy, vz]` (zero for stationary walls).
    pub velocity: [f64; 3],
    /// Whether the no-slip condition is enforced.
    pub is_no_slip: bool,
    /// Equivalent sand-grain roughness height (meters).
    pub roughness_height: f64,
}

/// Symmetry boundary condition.
///
/// Enforces zero normal velocity and zero normal gradient for all
/// scalar fields. No additional parameters are needed.
#[derive(Debug, Clone)]
pub struct SymmetryBC;

/// Outflow boundary condition.
///
/// Applies a zero-gradient (Neumann) condition for all transported
/// variables. This is the simplest convective-outlet model.
#[derive(Debug, Clone)]
pub struct OutflowBC;

/// Far-field boundary condition.
///
/// Characteristic-based far-field condition for compressible flows.
/// Specifies free-stream Mach number, static pressure, static
/// temperature, and the flow direction.
#[derive(Debug, Clone)]
pub struct FarFieldBC {
    /// Free-stream Mach number.
    pub mach: f64,
    /// Free-stream static pressure (Pa).
    pub pressure: f64,
    /// Free-stream static temperature (K).
    pub temperature: f64,
    /// Unit vector indicating the free-stream flow direction.
    pub velocity_direction: [f64; 3],
}

/// Empty boundary condition.
///
/// Used for front and back faces in 2D simulations so that those faces
/// are excluded from flux calculations.
#[derive(Debug, Clone)]
pub struct EmptyBC;

// ---------------------------------------------------------------------------
// BoundaryCondition — unified enum
// ---------------------------------------------------------------------------

/// A unified boundary condition enum.
///
/// Each variant wraps the corresponding parameter struct. This allows
/// heterogeneous storage of boundary conditions in a single collection.
#[derive(Debug, Clone)]
pub enum BoundaryCondition {
    /// Fixed velocity inlet.
    VelocityInlet(VelocityInletBC),
    /// Fixed pressure outlet.
    PressureOutlet(PressureOutletBC),
    /// Wall (no-slip or moving).
    Wall(WallBC),
    /// Symmetry plane.
    Symmetry(SymmetryBC),
    /// Zero-gradient outflow.
    Outflow(OutflowBC),
    /// Characteristic far-field.
    FarField(FarFieldBC),
    /// Empty (2D front/back).
    Empty(EmptyBC),
}

impl BoundaryCondition {
    /// Returns the [`BCType`] classification tag for this condition.
    pub fn bc_type(&self) -> BCType {
        match self {
            BoundaryCondition::VelocityInlet(_) => BCType::VelocityInlet,
            BoundaryCondition::PressureOutlet(_) => BCType::PressureOutlet,
            BoundaryCondition::Wall(_) => BCType::Wall,
            BoundaryCondition::Symmetry(_) => BCType::Symmetry,
            BoundaryCondition::Outflow(_) => BCType::Outflow,
            BoundaryCondition::FarField(_) => BCType::FarField,
            BoundaryCondition::Empty(_) => BCType::Empty,
        }
    }
}

// ---------------------------------------------------------------------------
// PatchBC — per-patch boundary condition
// ---------------------------------------------------------------------------

/// Boundary condition specification for a named mesh patch.
///
/// Associates a [`BoundaryCondition`] with a patch name that must match
/// one of the [`BoundaryPatch`](crate::mesh::BoundaryPatch) entries in
/// the mesh.
#[derive(Debug, Clone)]
pub struct PatchBC {
    /// Name of the boundary patch (must match a patch in the mesh).
    pub patch_name: String,
    /// The boundary condition applied to this patch.
    pub condition: BoundaryCondition,
}

// ---------------------------------------------------------------------------
// BoundaryManager
// ---------------------------------------------------------------------------

/// Manager for all boundary conditions in a simulation case.
///
/// The `BoundaryManager` holds a [`Vec`] of [`PatchBC`] entries, one per
/// named boundary patch. It provides methods to look up conditions by
/// patch name and to apply conditions to fields and linear systems
/// (implemented in the [`apply`](super::apply) submodule).
#[derive(Debug, Clone)]
pub struct BoundaryManager {
    /// Boundary condition specifications, one per patch.
    pub conditions: Vec<PatchBC>,
}

impl BoundaryManager {
    /// Creates an empty boundary manager with no conditions.
    pub fn new() -> Self {
        Self {
            conditions: Vec::new(),
        }
    }

    /// Adds a boundary condition for a named patch.
    ///
    /// If a condition for the same patch name already exists, it is
    /// replaced. Otherwise the new condition is appended.
    pub fn set_condition(&mut self, patch_name: &str, condition: BoundaryCondition) {
        if let Some(existing) = self
            .conditions
            .iter_mut()
            .find(|pbc| pbc.patch_name == patch_name)
        {
            existing.condition = condition;
        } else {
            self.conditions.push(PatchBC {
                patch_name: patch_name.to_string(),
                condition,
            });
        }
    }

    /// Looks up the boundary condition for a given patch name.
    ///
    /// Returns `None` if no condition has been assigned to the patch.
    pub fn get_condition(&self, patch_name: &str) -> Option<&BoundaryCondition> {
        self.conditions
            .iter()
            .find(|pbc| pbc.patch_name == patch_name)
            .map(|pbc| &pbc.condition)
    }

    /// Looks up the mutable boundary condition for a given patch name.
    ///
    /// Returns `None` if no condition has been assigned to the patch.
    pub fn get_condition_mut(&mut self, patch_name: &str) -> Option<&mut BoundaryCondition> {
        self.conditions
            .iter_mut()
            .find(|pbc| pbc.patch_name == patch_name)
            .map(|pbc| &mut pbc.condition)
    }

    /// Returns the number of patch boundary conditions stored.
    pub fn num_patches(&self) -> usize {
        self.conditions.len()
    }
}

impl Default for BoundaryManager {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// BoundaryError
// ---------------------------------------------------------------------------

/// Errors that can occur during boundary condition operations.
#[derive(Error, Debug)]
pub enum BoundaryError {
    /// No boundary condition was found for the specified patch.
    #[error("no boundary condition found for patch '{patch_name}'")]
    PatchNotFound {
        /// Name of the missing patch.
        patch_name: String,
    },

    /// A boundary condition type is incompatible with the requested
    /// operation.
    #[error("incompatible boundary condition type '{bc_type}' for operation on patch '{patch_name}'")]
    IncompatibleBCType {
        /// Name of the patch.
        patch_name: String,
        /// The boundary condition type that was found.
        bc_type: String,
    },

    /// A face index is out of range.
    #[error("face index {face_index} is out of range (mesh has {num_faces} faces)")]
    FaceIndexOutOfRange {
        /// The invalid face index.
        face_index: usize,
        /// Total number of faces in the mesh.
        num_faces: usize,
    },

    /// A cell index is out of range.
    #[error("cell index {cell_index} is out of range (mesh has {num_cells} cells)")]
    CellIndexOutOfRange {
        /// The invalid cell index.
        cell_index: usize,
        /// Total number of cells in the mesh.
        num_cells: usize,
    },

    /// The linear system size does not match the number of cells.
    #[error("linear system size {system_size} does not match mesh cell count {num_cells}")]
    SystemSizeMismatch {
        /// Size of the linear system.
        system_size: usize,
        /// Number of cells in the mesh.
        num_cells: usize,
    },
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bc_type_serde_roundtrip() {
        let bc = BCType::VelocityInlet;
        let json = serde_json::to_string(&bc).expect("serialize");
        let deserialized: BCType = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(bc, deserialized);
    }

    #[test]
    fn test_bc_type_all_variants_serde() {
        let variants = [
            BCType::VelocityInlet,
            BCType::PressureOutlet,
            BCType::Wall,
            BCType::Symmetry,
            BCType::Periodic,
            BCType::Outflow,
            BCType::FarField,
            BCType::Empty,
        ];
        for v in &variants {
            let json = serde_json::to_string(v).expect("serialize");
            let back: BCType = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(v, &back);
        }
    }

    #[test]
    fn test_velocity_inlet_bc() {
        let bc = VelocityInletBC {
            velocity: [1.0, 0.0, 0.0],
            turbulence_intensity: 0.05,
            turbulence_length_scale: 0.01,
        };
        assert!((bc.velocity[0] - 1.0).abs() < f64::EPSILON);
        assert!((bc.turbulence_intensity - 0.05).abs() < f64::EPSILON);
    }

    #[test]
    fn test_pressure_outlet_bc() {
        let bc = PressureOutletBC {
            gauge_pressure: 0.0,
            backflow_suppression: true,
        };
        assert!(bc.backflow_suppression);
    }

    #[test]
    fn test_wall_bc() {
        let bc = WallBC {
            velocity: [0.0; 3],
            is_no_slip: true,
            roughness_height: 0.0,
        };
        assert!(bc.is_no_slip);
    }

    #[test]
    fn test_far_field_bc() {
        let bc = FarFieldBC {
            mach: 0.8,
            pressure: 101325.0,
            temperature: 300.0,
            velocity_direction: [1.0, 0.0, 0.0],
        };
        assert!((bc.mach - 0.8).abs() < f64::EPSILON);
    }

    #[test]
    fn test_boundary_condition_bc_type() {
        let bc = BoundaryCondition::VelocityInlet(VelocityInletBC {
            velocity: [1.0, 0.0, 0.0],
            turbulence_intensity: 0.05,
            turbulence_length_scale: 0.01,
        });
        assert_eq!(bc.bc_type(), BCType::VelocityInlet);

        let bc = BoundaryCondition::Symmetry(SymmetryBC);
        assert_eq!(bc.bc_type(), BCType::Symmetry);
    }

    #[test]
    fn test_boundary_manager_set_get() {
        let mut mgr = BoundaryManager::new();
        assert_eq!(mgr.num_patches(), 0);

        mgr.set_condition(
            "inlet",
            BoundaryCondition::VelocityInlet(VelocityInletBC {
                velocity: [1.0, 0.0, 0.0],
                turbulence_intensity: 0.05,
                turbulence_length_scale: 0.01,
            }),
        );
        assert_eq!(mgr.num_patches(), 1);

        let cond = mgr.get_condition("inlet");
        assert!(cond.is_some());

        let cond = mgr.get_condition("nonexistent");
        assert!(cond.is_none());
    }

    #[test]
    fn test_boundary_manager_replace_condition() {
        let mut mgr = BoundaryManager::new();
        mgr.set_condition(
            "wall",
            BoundaryCondition::Wall(WallBC {
                velocity: [0.0; 3],
                is_no_slip: true,
                roughness_height: 0.0,
            }),
        );
        assert_eq!(mgr.num_patches(), 1);

        // Replace with a different condition
        mgr.set_condition("wall", BoundaryCondition::Symmetry(SymmetryBC));
        assert_eq!(mgr.num_patches(), 1);

        let cond = mgr.get_condition("wall").expect("should exist");
        assert!(matches!(cond, BoundaryCondition::Symmetry(_)));
    }

    #[test]
    fn test_boundary_manager_default() {
        let mgr = BoundaryManager::default();
        assert_eq!(mgr.num_patches(), 0);
    }

    #[test]
    fn test_boundary_error_display() {
        let err = BoundaryError::PatchNotFound {
            patch_name: "inlet".to_string(),
        };
        let msg = format!("{err}");
        assert!(msg.contains("inlet"));

        let err = BoundaryError::FaceIndexOutOfRange {
            face_index: 100,
            num_faces: 50,
        };
        let msg = format!("{err}");
        assert!(msg.contains("100"));
    }
}
