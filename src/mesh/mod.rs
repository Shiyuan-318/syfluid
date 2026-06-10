//! Mesh module for SyFluid CFD solver.
//!
//! This module provides the core mesh data structures and I/O utilities
//! for representing and reading computational meshes used in finite-volume
//! CFD simulations.
//!
//! # Overview
//!
//! A [`Mesh`] consists of [`Node`]s, [`Face`]s, and [`Cell`]s connected
//! through index-based relationships. Boundary conditions are applied
//! through [`BoundaryPatch`] groups.
//!
//! # Module structure
//!
//! - [`node`] — Mesh vertex with index and coordinates.
//! - [`face`] — Mesh face with owner/neighbor connectivity and area vector.
//! - [`cell`] — Volumetric cell with volume, centroid, and connectivity.
//! - [`boundary`] — Boundary patches and condition types.
//! - [`io_gmsh`] — Gmsh ASCII v4 format reader.
//! - [`quality`] — Mesh quality assessment (non-orthogonality, skewness, etc.).
//!
//! # Example
//!
//! ```ignore
//! use syfluid::mesh::io_gmsh::read_gmsh;
//! use syfluid::mesh::quality::check_mesh_quality;
//! use std::fs::File;
//!
//! let file = File::open("cavity.msh")?;
//! let mesh = read_gmsh(file)?;
//! let report = check_mesh_quality(&mesh);
//! println!("{}", report);
//! ```
//!
//! # Author
//!
//! Shiyuan

pub mod boundary;
pub mod cell;
pub mod dynamic;
pub mod face;
pub mod io_gmsh;
pub mod node;
pub mod quality;

use thiserror::Error;

pub use boundary::{BoundaryPatch, BoundaryType};
pub use cell::Cell;
pub use dynamic::{DynamicMesh, MeshMotion};
pub use face::Face;
pub use node::Node;

/// Errors that can occur during mesh operations.
#[derive(Error, Debug)]
pub enum MeshError {
    /// The mesh file format is invalid or unsupported.
    #[error("invalid mesh format: {0}")]
    InvalidFormat(String),

    /// An I/O error occurred while reading the mesh file.
    #[error("I/O error: {0}")]
    IoError(String),

    /// A consistency error was detected in the mesh topology.
    #[error("mesh consistency error: {0}")]
    ConsistencyError(String),

    /// An element type is not supported by the reader.
    #[error("unsupported element type: {0}")]
    UnsupportedElementType(String),
}

/// A computational mesh for finite-volume CFD simulations.
///
/// The mesh stores all geometric and topological data needed by the
/// solver: nodes, faces, cells, and boundary patches. Connectivity is
/// expressed through index-based relationships.
///
/// # Fields
///
/// - `nodes` — All mesh vertices.
/// - `faces` — All mesh faces (internal and boundary).
/// - `cells` — All volumetric (or areal in 2D) cells.
/// - `boundary_patches` — Named groups of boundary faces with BC types.
/// - `dimension` — Spatial dimension (2 or 3).
///
/// # Examples
///
/// ```
/// use syfluid::mesh::{Mesh, Node, Face, Cell, BoundaryPatch, BoundaryType};
///
/// let mesh = Mesh {
///     nodes: vec![Node::new(0, [0.0, 0.0, 0.0])],
///     faces: vec![],
///     cells: vec![],
///     boundary_patches: vec![],
///     dimension: 3,
/// };
/// assert_eq!(mesh.dimension, 3);
/// assert_eq!(mesh.num_nodes(), 1);
/// ```
#[derive(Debug, Clone)]
pub struct Mesh {
    /// All mesh nodes.
    pub nodes: Vec<Node>,
    /// All mesh faces (internal and boundary).
    pub faces: Vec<Face>,
    /// All mesh cells.
    pub cells: Vec<Cell>,
    /// Boundary patches grouping faces by boundary condition.
    pub boundary_patches: Vec<BoundaryPatch>,
    /// Spatial dimension of the mesh (2 or 3).
    pub dimension: usize,
}

impl Mesh {
    /// Constructs an empty mesh with the given dimension.
    ///
    /// # Arguments
    ///
    /// * `dimension` - Spatial dimension (2 or 3).
    pub fn new(dimension: usize) -> Self {
        Self {
            nodes: Vec::new(),
            faces: Vec::new(),
            cells: Vec::new(),
            boundary_patches: Vec::new(),
            dimension,
        }
    }

    /// Returns the number of nodes in the mesh.
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the number of faces in the mesh.
    pub fn num_faces(&self) -> usize {
        self.faces.len()
    }

    /// Returns the number of cells in the mesh.
    pub fn num_cells(&self) -> usize {
        self.cells.len()
    }

    /// Returns the number of internal faces (faces with both owner and neighbor).
    pub fn num_internal_faces(&self) -> usize {
        self.faces.iter().filter(|f| f.neighbor.is_some()).count()
    }

    /// Returns the number of boundary faces (faces with no neighbor).
    pub fn num_boundary_faces(&self) -> usize {
        self.faces.iter().filter(|f| f.neighbor.is_none()).count()
    }

    /// Returns the total number of boundary patches.
    pub fn num_boundary_patches(&self) -> usize {
        self.boundary_patches.len()
    }

    /// Returns the total volume of all cells.
    pub fn total_volume(&self) -> f64 {
        self.cells.iter().map(|c| c.volume).sum()
    }

    /// Finds a boundary patch by name.
    ///
    /// Returns `None` if no patch with the given name exists.
    pub fn find_patch(&self, name: &str) -> Option<&BoundaryPatch> {
        self.boundary_patches.iter().find(|p| p.name == name)
    }

    /// Builds a cell-to-cell adjacency map from face connectivity.
    ///
    /// Returns a vector where entry `i` contains the indices of all cells
    /// that share an internal face with cell `i`.
    pub fn cell_adjacency(&self) -> Vec<Vec<usize>> {
        let mut adjacency = vec![Vec::new(); self.cells.len()];
        for face in &self.faces {
            if let Some(neighbor) = face.neighbor {
                adjacency[face.owner].push(neighbor);
                adjacency[neighbor].push(face.owner);
            }
        }
        adjacency
    }

    /// Performs basic consistency checks on the mesh.
    ///
    /// Returns `Ok(())` if the mesh is consistent, or a
    /// [`MeshError::ConsistencyError`] describing the first issue found.
    pub fn validate(&self) -> Result<(), MeshError> {
        // Check face owner indices are valid
        for face in &self.faces {
            if face.owner >= self.cells.len() {
                return Err(MeshError::ConsistencyError(format!(
                    "Face {} has invalid owner cell index {} (num_cells={})",
                    face.index,
                    face.owner,
                    self.cells.len()
                )));
            }
            if let Some(ni) = face.neighbor {
                if ni >= self.cells.len() {
                    return Err(MeshError::ConsistencyError(format!(
                        "Face {} has invalid neighbor cell index {} (num_cells={})",
                        face.index,
                        ni,
                        self.cells.len()
                    )));
                }
            }
        }

        // Check cell face indices are valid
        for cell in &self.cells {
            for &fi in &cell.face_indices {
                if fi >= self.faces.len() {
                    return Err(MeshError::ConsistencyError(format!(
                        "Cell {} references invalid face index {} (num_faces={})",
                        cell.index,
                        fi,
                        self.faces.len()
                    )));
                }
            }
        }

        // Check node indices in faces
        for face in &self.faces {
            for &ni in &face.node_indices {
                if ni >= self.nodes.len() {
                    return Err(MeshError::ConsistencyError(format!(
                        "Face {} references invalid node index {} (num_nodes={})",
                        face.index,
                        ni,
                        self.nodes.len()
                    )));
                }
            }
        }

        // Check dimension is 2 or 3
        if self.dimension != 2 && self.dimension != 3 {
            return Err(MeshError::ConsistencyError(format!(
                "Invalid mesh dimension: {} (expected 2 or 3)",
                self.dimension
            )));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mesh_new() {
        let mesh = Mesh::new(3);
        assert_eq!(mesh.dimension, 3);
        assert_eq!(mesh.num_nodes(), 0);
        assert_eq!(mesh.num_faces(), 0);
        assert_eq!(mesh.num_cells(), 0);
    }

    #[test]
    fn test_mesh_counts() {
        let mesh = Mesh {
            nodes: vec![
                Node::new(0, [0.0; 3]),
                Node::new(1, [1.0; 3]),
            ],
            faces: vec![
                Face::new(0, 0, Some(1), [1.0, 0.0, 0.0], [0.5; 3], vec![0, 1]),
                Face::new(1, 0, None, [0.0, 1.0, 0.0], [0.0; 3], vec![0]),
            ],
            cells: vec![
                Cell::new(0, [0.5; 3], 1.0, vec![0, 1], vec![1], vec![0, 1]),
                Cell::new(1, [1.5; 3], 1.0, vec![0], vec![0], vec![0, 1]),
            ],
            boundary_patches: vec![BoundaryPatch::new(
                "wall".to_string(),
                vec![1],
                BoundaryType::Wall,
            )],
            dimension: 3,
        };

        assert_eq!(mesh.num_nodes(), 2);
        assert_eq!(mesh.num_faces(), 2);
        assert_eq!(mesh.num_cells(), 2);
        assert_eq!(mesh.num_internal_faces(), 1);
        assert_eq!(mesh.num_boundary_faces(), 1);
        assert_eq!(mesh.num_boundary_patches(), 1);
        assert!((mesh.total_volume() - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_mesh_validate_ok() {
        let mesh = Mesh {
            nodes: vec![Node::new(0, [0.0; 3]), Node::new(1, [1.0; 3])],
            faces: vec![Face::new(0, 0, None, [1.0, 0.0, 0.0], [0.5; 3], vec![0, 1])],
            cells: vec![Cell::new(0, [0.5; 3], 1.0, vec![0], vec![], vec![0, 1])],
            boundary_patches: vec![],
            dimension: 3,
        };
        assert!(mesh.validate().is_ok());
    }

    #[test]
    fn test_mesh_validate_invalid_owner() {
        let mesh = Mesh {
            nodes: vec![Node::new(0, [0.0; 3])],
            faces: vec![Face::new(0, 99, None, [1.0, 0.0, 0.0], [0.5; 3], vec![0])],
            cells: vec![Cell::new(0, [0.5; 3], 1.0, vec![0], vec![], vec![0])],
            boundary_patches: vec![],
            dimension: 3,
        };
        assert!(mesh.validate().is_err());
    }

    #[test]
    fn test_mesh_validate_invalid_dimension() {
        let mesh = Mesh {
            nodes: vec![],
            faces: vec![],
            cells: vec![],
            boundary_patches: vec![],
            dimension: 4,
        };
        assert!(mesh.validate().is_err());
    }
}
