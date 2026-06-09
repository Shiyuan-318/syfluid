//! Probe/monitor point interpolation for field monitoring.
//!
//! Provides probe points that sample field values at specific locations
//! within the mesh. Each probe finds the nearest cell center and
//! returns the cell-centered value when sampled.
//!
//! # Author
//!
//! Shiyuan

use crate::discretization::fvm::{ScalarField, VectorField};
use crate::mesh::Mesh;

/// A probe point for monitoring field values at a specific location.
///
/// The probe is associated with the nearest cell in the mesh. When
/// sampled, it returns the cell-centered value of the field at that
/// nearest cell.
#[derive(Debug, Clone)]
pub struct Probe {
    /// Name identifier for this probe.
    pub name: String,
    /// Physical location of the probe point [x, y, z].
    pub location: [f64; 3],
    /// Index of the nearest mesh cell.
    pub cell_index: usize,
}

impl Probe {
    /// Creates a new probe at the given location, finding the nearest cell in the mesh.
    ///
    /// # Arguments
    ///
    /// * `name`     - Identifier for this probe.
    /// * `location` - Physical coordinates of the probe point.
    /// * `mesh`     - The computational mesh to search for the nearest cell.
    ///
    /// # Returns
    ///
    /// A new `Probe` associated with the nearest cell. If the mesh is empty,
    /// the cell_index is set to 0 (which is invalid; the caller should ensure
    /// the mesh is non-empty before creating probes).
    pub fn new(name: &str, location: [f64; 3], mesh: &Mesh) -> Self {
        let cell_index = find_nearest_cell(mesh, location);
        Self {
            name: name.to_string(),
            location,
            cell_index,
        }
    }

    /// Samples a scalar field value at this probe's location.
    ///
    /// Returns the value of the scalar field at the nearest cell center.
    /// If the cell index is out of bounds, returns 0.0.
    ///
    /// # Arguments
    ///
    /// * `field` - The scalar field to sample.
    pub fn sample_scalar(&self, field: &ScalarField) -> f64 {
        field.values.get(self.cell_index).copied().unwrap_or(0.0)
    }

    /// Samples a vector field value at this probe's location.
    ///
    /// Returns the value of the vector field at the nearest cell center.
    /// If the cell index is out of bounds, returns `[0.0; 3]`.
    ///
    /// # Arguments
    ///
    /// * `field` - The vector field to sample.
    pub fn sample_vector(&self, field: &VectorField) -> [f64; 3] {
        let x = field.x.values.get(self.cell_index).copied().unwrap_or(0.0);
        let y = field.y.values.get(self.cell_index).copied().unwrap_or(0.0);
        let z = field.z.values.get(self.cell_index).copied().unwrap_or(0.0);
        [x, y, z]
    }
}

/// Finds the index of the cell whose center is nearest to the given point.
///
/// Uses a brute-force search over all cell centers. For large meshes,
/// a spatial indexing structure (e.g., KD-tree) would be more efficient,
/// but this simple approach is sufficient for moderate mesh sizes.
///
/// # Arguments
///
/// * `mesh`  - The computational mesh.
/// * `point` - The target point [x, y, z].
///
/// # Returns
///
/// The index of the nearest cell. Returns 0 if the mesh is empty
/// (callers should ensure the mesh is non-empty).
pub fn find_nearest_cell(mesh: &Mesh, point: [f64; 3]) -> usize {
    if mesh.cells.is_empty() {
        return 0;
    }

    let mut best_idx = 0;
    let mut best_dist_sq = f64::MAX;

    for cell in &mesh.cells {
        let dx = cell.center[0] - point[0];
        let dy = cell.center[1] - point[1];
        let dz = cell.center[2] - point[2];
        let dist_sq = dx * dx + dy * dy + dz * dz;

        if dist_sq < best_dist_sq {
            best_dist_sq = dist_sq;
            best_idx = cell.index;
        }
    }

    best_idx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{BoundaryPatch, BoundaryType, Cell, Face, Mesh, Node};

    /// Builds a simple 3-cell mesh along the x-axis.
    fn build_test_mesh() -> Mesh {
        let nodes = vec![
            Node::new(0, [0.0, 0.0, 0.0]),
            Node::new(1, [0.5, 0.0, 0.0]),
            Node::new(2, [1.0, 0.0, 0.0]),
            Node::new(3, [1.5, 0.0, 0.0]),
            Node::new(4, [2.0, 0.0, 0.0]),
            Node::new(5, [2.5, 0.0, 0.0]),
            Node::new(6, [3.0, 0.0, 0.0]),
        ];

        let faces = vec![
            Face::new(0, 0, None, [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], vec![0]),
            Face::new(1, 0, Some(1), [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], vec![1]),
            Face::new(2, 1, Some(2), [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], vec![2]),
            Face::new(3, 2, None, [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], vec![3]),
        ];

        let cells = vec![
            Cell::new(0, [0.5, 0.0, 0.0], 1.0, vec![0, 1], vec![1], vec![0, 1]),
            Cell::new(1, [1.5, 0.0, 0.0], 1.0, vec![1, 2], vec![0, 2], vec![1, 2]),
            Cell::new(2, [2.5, 0.0, 0.0], 1.0, vec![2, 3], vec![1], vec![2, 3]),
        ];

        let patches = vec![BoundaryPatch::new("left".to_string(), vec![0], BoundaryType::Wall)];

        Mesh {
            nodes,
            faces,
            cells,
            boundary_patches: patches,
            dimension: 3,
        }
    }

    #[test]
    fn test_find_nearest_cell_exact() {
        let mesh = build_test_mesh();
        assert_eq!(find_nearest_cell(&mesh, [0.5, 0.0, 0.0]), 0);
        assert_eq!(find_nearest_cell(&mesh, [1.5, 0.0, 0.0]), 1);
        assert_eq!(find_nearest_cell(&mesh, [2.5, 0.0, 0.0]), 2);
    }

    #[test]
    fn test_find_nearest_cell_between() {
        let mesh = build_test_mesh();
        // Point at x=1.2 is nearest to cell 1 (center at 1.5)
        assert_eq!(find_nearest_cell(&mesh, [1.2, 0.0, 0.0]), 1);
        // Point at x=0.8 is nearest to cell 0 (center at 0.5)
        assert_eq!(find_nearest_cell(&mesh, [0.8, 0.0, 0.0]), 0);
    }

    #[test]
    fn test_find_nearest_cell_outside() {
        let mesh = build_test_mesh();
        // Point far to the right, nearest to cell 2
        assert_eq!(find_nearest_cell(&mesh, [10.0, 0.0, 0.0]), 2);
        // Point far to the left, nearest to cell 0
        assert_eq!(find_nearest_cell(&mesh, [-10.0, 0.0, 0.0]), 0);
    }

    #[test]
    fn test_find_nearest_cell_empty_mesh() {
        let mesh = Mesh::new(3);
        let idx = find_nearest_cell(&mesh, [0.0, 0.0, 0.0]);
        assert_eq!(idx, 0);
    }

    #[test]
    fn test_probe_new() {
        let mesh = build_test_mesh();
        let probe = Probe::new("test_probe", [1.5, 0.0, 0.0], &mesh);
        assert_eq!(probe.name, "test_probe");
        assert_eq!(probe.location, [1.5, 0.0, 0.0]);
        assert_eq!(probe.cell_index, 1);
    }

    #[test]
    fn test_probe_sample_scalar() {
        let mesh = build_test_mesh();
        let probe = Probe::new("p1", [1.5, 0.0, 0.0], &mesh);

        let field = ScalarField::constant("phi", 3, 2, 0.0);
        let mut field = field;
        field.values[0] = 10.0;
        field.values[1] = 20.0;
        field.values[2] = 30.0;

        let value = probe.sample_scalar(&field);
        assert!((value - 20.0).abs() < 1e-10);
    }

    #[test]
    fn test_probe_sample_vector() {
        let mesh = build_test_mesh();
        let probe = Probe::new("p2", [0.5, 0.0, 0.0], &mesh);

        let field = VectorField::constant("U", 3, 2, 0.0, 0.0, 0.0);
        let mut field = field;
        field.x.values[0] = 1.0;
        field.y.values[0] = 2.0;
        field.z.values[0] = 3.0;

        let value = probe.sample_vector(&field);
        assert_eq!(value, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_probe_sample_out_of_bounds() {
        // Create a probe with an invalid cell_index to test graceful handling
        let probe = Probe {
            name: "bad_probe".to_string(),
            location: [0.0, 0.0, 0.0],
            cell_index: 999,
        };

        let scalar = ScalarField::constant("p", 2, 1, 1.0);
        let vector = VectorField::constant("U", 2, 1, 1.0, 0.0, 0.0);

        assert_eq!(probe.sample_scalar(&scalar), 0.0);
        assert_eq!(probe.sample_vector(&vector), [0.0; 3]);
    }

    #[test]
    fn test_multiple_probes() {
        let mesh = build_test_mesh();
        let probes = vec![
            Probe::new("left", [0.5, 0.0, 0.0], &mesh),
            Probe::new("center", [1.5, 0.0, 0.0], &mesh),
            Probe::new("right", [2.5, 0.0, 0.0], &mesh),
        ];

        let field = ScalarField::constant("p", 3, 2, 0.0);
        let mut field = field;
        field.values[0] = 100.0;
        field.values[1] = 200.0;
        field.values[2] = 300.0;

        assert!((probes[0].sample_scalar(&field) - 100.0).abs() < 1e-10);
        assert!((probes[1].sample_scalar(&field) - 200.0).abs() < 1e-10);
        assert!((probes[2].sample_scalar(&field) - 300.0).abs() < 1e-10);
    }
}
