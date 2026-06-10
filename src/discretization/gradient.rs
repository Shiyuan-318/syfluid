//! Gradient reconstruction schemes for FVM.
//!
//! Provides Green-Gauss gradient computation for scalar and vector fields
//! defined on cell centers. The Green-Gauss approach uses the Gauss
//! divergence theorem to convert volume integrals of gradients into
//! surface integrals, which are then approximated using face-interpolated
//! values.
//!
//! # Green-Gauss Gradient
//!
//! For a scalar field φ, the gradient at cell center *P* is:
//!
//! ```text
//! ∇φ_P ≈ (1/V_P) Σ_f [ φ_f · S_f ]
//! ```
//!
//! where the sum is over the faces of cell *P*, `φ_f` is the face-interpolated
//! value, `S_f` is the face area vector, and `V_P` is the cell volume.
//!
//! # Author
//!
//! Shiyuan

use crate::mesh::Mesh;
use crate::discretization::fvm::{ScalarField, VectorField};
use rayon::prelude::*;

/// Compute the Green-Gauss gradient of a scalar field.
///
/// Returns a gradient vector `[gx, gy, gz]` at each cell center.
///
/// # Face Interpolation
///
/// - **Internal faces**: arithmetic average of owner and neighbor values.
/// - **Boundary faces**: the corresponding entry from `field.boundary_values`.
///
/// # Arguments
///
/// * `field` — the scalar field to differentiate
/// * `mesh`  — the computational mesh
///
/// # Panics
///
/// Panics if `field.values.len() != mesh.num_cells()`.
pub fn green_gauss_gradient(field: &ScalarField, mesh: &Mesh) -> Vec<[f64; 3]> {
    let n_cells = mesh.num_cells();
    assert_eq!(
        field.values.len(),
        n_cells,
        "scalar field length does not match mesh cell count"
    );

    let mut grad = vec![[0.0f64; 3]; n_cells];

    // Build a mapping from face index -> boundary value index.
    // Boundary values in ScalarField are ordered the same as boundary
    // faces appear in mesh.faces.
    let boundary_indices = build_boundary_index_map(mesh);

    // Accumulate face contributions
    for face in &mesh.faces {
        let sf = face.area_vector; // [f64; 3]
        let phi_f = if face.is_internal() {
            // Arithmetic average of owner and neighbor cell values
            let owner_val = field.values[face.owner];
            let neighbor_idx = face.neighbor.expect("internal face must have neighbor");
            let neighbor_val = field.values[neighbor_idx];
            0.5 * (owner_val + neighbor_val)
        } else {
            // Boundary face: use boundary value
            let bidx = boundary_indices[face.index];
            field.boundary_values[bidx]
        };

        // Add contribution to owner cell: +φ_f * S_f
        let owner = face.owner;
        grad[owner][0] += phi_f * sf[0];
        grad[owner][1] += phi_f * sf[1];
        grad[owner][2] += phi_f * sf[2];

        // Subtract contribution from neighbor cell (outward normal points away from owner)
        if let Some(neighbor) = face.neighbor {
            grad[neighbor][0] -= phi_f * sf[0];
            grad[neighbor][1] -= phi_f * sf[1];
            grad[neighbor][2] -= phi_f * sf[2];
        }
    }

    // Divide by cell volume
    for (i, cell) in mesh.cells.iter().enumerate() {
        if cell.volume.abs() > 1e-30 {
            grad[i][0] /= cell.volume;
            grad[i][1] /= cell.volume;
            grad[i][2] /= cell.volume;
        }
    }

    grad
}

/// Compute the Green-Gauss gradient of a scalar field using Rayon parallelization.
///
/// This is the parallel version of [`green_gauss_gradient`]. It computes the
/// same gradient but distributes the cell-level work across multiple threads
/// using Rayon's `par_iter`.
///
/// # Algorithm
///
/// The parallelization strategy is:
/// 1. Pre-compute per-face contributions (face-interpolated value × area vector)
///    sequentially, since faces may share cells and the contribution pattern
///    is not easily decomposable.
/// 2. Accumulate face contributions to each cell in parallel by partitioning
///    faces across threads with thread-local gradient buffers.
/// 3. Divide by cell volume in parallel.
///
/// # Face Interpolation
///
/// - **Internal faces**: arithmetic average of owner and neighbor values.
/// - **Boundary faces**: the corresponding entry from `field.boundary_values`.
///
/// # Arguments
///
/// * `field` — the scalar field to differentiate
/// * `mesh`  — the computational mesh
///
/// # Panics
///
/// Panics if `field.values.len() != mesh.num_cells()`.
///
/// # Author
///
/// Shiyuan
pub fn par_green_gauss_gradient(field: &ScalarField, mesh: &Mesh) -> Vec<[f64; 3]> {
    let n_cells = mesh.num_cells();
    assert_eq!(
        field.values.len(),
        n_cells,
        "scalar field length does not match mesh cell count"
    );

    let boundary_indices = build_boundary_index_map(mesh);

    // Pre-compute face contributions: (owner, neighbor_option, phi_f * sf)
    let face_contributions: Vec<(usize, Option<usize>, [f64; 3])> = mesh
        .faces
        .iter()
        .map(|face| {
            let sf = face.area_vector;
            let phi_f = if face.is_internal() {
                let owner_val = field.values[face.owner];
                let neighbor_idx = face.neighbor.expect("internal face must have neighbor");
                let neighbor_val = field.values[neighbor_idx];
                0.5 * (owner_val + neighbor_val)
            } else {
                let bidx = boundary_indices[face.index];
                field.boundary_values[bidx]
            };

            let contrib = [phi_f * sf[0], phi_f * sf[1], phi_f * sf[2]];
            (face.owner, face.neighbor, contrib)
        })
        .collect();

    // Parallel accumulation using thread-local gradient buffers.
    // Each thread collects its own partial gradient, then we reduce.
    let thread_grads: Vec<Vec<[f64; 3]>> = face_contributions
        .par_iter()
        .fold(
            || vec![[0.0f64; 3]; n_cells],
            |mut local_grad, (owner, neighbor, contrib)| {
                // Add contribution to owner cell: +φ_f * S_f
                local_grad[*owner][0] += contrib[0];
                local_grad[*owner][1] += contrib[1];
                local_grad[*owner][2] += contrib[2];

                // Subtract contribution from neighbor cell
                if let Some(nb) = neighbor {
                    local_grad[*nb][0] -= contrib[0];
                    local_grad[*nb][1] -= contrib[1];
                    local_grad[*nb][2] -= contrib[2];
                }
                local_grad
            },
        )
        .collect();

    // Merge thread-local gradients
    let mut grad = vec![[0.0f64; 3]; n_cells];
    for tg in &thread_grads {
        for i in 0..n_cells {
            grad[i][0] += tg[i][0];
            grad[i][1] += tg[i][1];
            grad[i][2] += tg[i][2];
        }
    }

    // Divide by cell volume in parallel
    grad.par_iter_mut()
        .zip(mesh.cells.par_iter())
        .for_each(|(g, cell)| {
            if cell.volume.abs() > 1e-30 {
                g[0] /= cell.volume;
                g[1] /= cell.volume;
                g[2] /= cell.volume;
            }
        });

    grad
}

/// Compute the Green-Gauss gradient of a vector field.
///
/// Returns a gradient tensor `[[dUx/dx, dUx/dy, dUx/dz],
/// [dUy/dx, dUy/dy, dUy/dz], [dUz/dx, dUz/dy, dUz/dz]]`
/// at each cell center.
///
/// This is computed by applying the scalar Green-Gauss gradient to
/// each component independently.
///
/// # Arguments
///
/// * `field` — the vector field to differentiate
/// * `mesh`  — the computational mesh
pub fn green_gauss_gradient_vector(field: &VectorField, mesh: &Mesh) -> Vec<[[f64; 3]; 3]> {
    let grad_x = green_gauss_gradient(&field.x, mesh);
    let grad_y = green_gauss_gradient(&field.y, mesh);
    let grad_z = green_gauss_gradient(&field.z, mesh);

    let n_cells = mesh.num_cells();
    let mut grad = vec![[[0.0f64; 3]; 3]; n_cells];

    for i in 0..n_cells {
        // Row 0: gradient of x-component
        grad[i][0] = grad_x[i];
        // Row 1: gradient of y-component
        grad[i][1] = grad_y[i];
        // Row 2: gradient of z-component
        grad[i][2] = grad_z[i];
    }

    grad
}

/// Build a mapping from face index to boundary value index.
///
/// Boundary values in `ScalarField::boundary_values` are ordered
/// by the order in which boundary faces appear in `mesh.faces`.
fn build_boundary_index_map(mesh: &Mesh) -> Vec<usize> {
    let n_faces = mesh.num_faces();
    let mut mapping = vec![0usize; n_faces];
    let mut bidx = 0;

    for face in &mesh.faces {
        if face.is_boundary() {
            mapping[face.index] = bidx;
            bidx += 1;
        }
    }

    mapping
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{BoundaryPatch, BoundaryType, Cell, Face, Node};

    /// Build a simple 2-cell 1D mesh along the x-axis.
    ///
    /// ```text
    /// |  cell0  |  cell1  |
    /// x=0      x=0.5     x=1.0
    /// ```
    ///
    /// Each cell has volume 0.5. The internal face is at x=0.5.
    /// Boundary faces at x=0 and x=1.
    fn build_two_cell_mesh() -> Mesh {
        let nodes = vec![
            Node::new(0, [0.0, 0.0, 0.0]),
            Node::new(1, [0.5, 0.0, 0.0]),
            Node::new(2, [1.0, 0.0, 0.0]),
        ];

        // Face 0: left boundary (x=0), normal points in -x direction
        let face0 = Face::new(
            0,
            0,
            None,
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            vec![0],
        );

        // Face 1: internal face (x=0.5), normal points in +x direction (from owner=0)
        let face1 = Face::new(
            1,
            0,
            Some(1),
            [1.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            vec![1],
        );

        // Face 2: right boundary (x=1), normal points in +x direction
        let face2 = Face::new(
            2,
            1,
            None,
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            vec![2],
        );

        let faces = vec![face0, face1, face2];

        let cell0 = Cell::new(
            0,
            [0.25, 0.0, 0.0],
            0.5,
            vec![0, 1],
            vec![1],
            vec![0, 1],
        );

        let cell1 = Cell::new(
            1,
            [0.75, 0.0, 0.0],
            0.5,
            vec![1, 2],
            vec![0],
            vec![1, 2],
        );

        let cells = vec![cell0, cell1];

        let boundary_patches = vec![
            BoundaryPatch::new("left".to_string(), vec![0], BoundaryType::Wall),
            BoundaryPatch::new("right".to_string(), vec![2], BoundaryType::Wall),
        ];

        Mesh {
            nodes,
            faces,
            cells,
            boundary_patches,
            dimension: 1,
        }
    }

    #[test]
    fn test_gradient_linear_field() {
        // φ(x) = x  =>  ∇φ = (1, 0, 0) everywhere
        let mesh = build_two_cell_mesh();
        let mut field = ScalarField::zeros("phi", mesh.num_cells(), mesh.num_boundary_faces());

        // Cell center values: cell0 at x=0.25, cell1 at x=0.75
        field.values[0] = 0.25;
        field.values[1] = 0.75;

        // Boundary values: left face at x=0, right face at x=1
        field.boundary_values[0] = 0.0; // left boundary
        field.boundary_values[1] = 1.0; // right boundary

        let grad = green_gauss_gradient(&field, &mesh);

        // Cell 0:
        //   face 0 (left boundary): φ_f = 0.0, S_f = (-1,0,0) => contribution = (0,0,0)
        //   face 1 (internal):       φ_f = 0.5, S_f = (1,0,0)  => contribution = (0.5,0,0)
        //   grad = (0.5 / 0.5, 0, 0) = (1, 0, 0)
        assert!(
            (grad[0][0] - 1.0).abs() < 1e-12,
            "cell 0 grad_x = {}",
            grad[0][0]
        );
        assert!(grad[0][1].abs() < 1e-12);
        assert!(grad[0][2].abs() < 1e-12);

        // Cell 1:
        //   face 1 (internal):        φ_f = 0.5, S_f = (1,0,0) => contribution = (-0.5,0,0) (subtracted)
        //   face 2 (right boundary):  φ_f = 1.0, S_f = (1,0,0) => contribution = (1.0,0,0)
        //   grad = (0.5 / 0.5, 0, 0) = (1, 0, 0)
        assert!(
            (grad[1][0] - 1.0).abs() < 1e-12,
            "cell 1 grad_x = {}",
            grad[1][0]
        );
        assert!(grad[1][1].abs() < 1e-12);
        assert!(grad[1][2].abs() < 1e-12);
    }

    #[test]
    fn test_gradient_constant_field() {
        // φ = const => ∇φ = 0
        let mesh = build_two_cell_mesh();
        let mut field = ScalarField::constant("phi", mesh.num_cells(), mesh.num_boundary_faces(), 5.0);

        // Boundary values also constant
        field.boundary_values[0] = 5.0;
        field.boundary_values[1] = 5.0;

        let grad = green_gauss_gradient(&field, &mesh);

        for i in 0..mesh.num_cells() {
            assert!(
                grad[i][0].abs() < 1e-12,
                "cell {i} grad_x should be zero, got {}",
                grad[i][0]
            );
            assert!(grad[i][1].abs() < 1e-12);
            assert!(grad[i][2].abs() < 1e-12);
        }
    }

    #[test]
    fn test_gradient_vector_field() {
        // U = (x, 0, 0) => ∇U = [[1,0,0],[0,0,0],[0,0,0]]
        let mesh = build_two_cell_mesh();
        let mut field = VectorField::zeros("U", mesh.num_cells(), mesh.num_boundary_faces());

        // x-component: Ux = x
        field.x.values[0] = 0.25;
        field.x.values[1] = 0.75;
        field.x.boundary_values[0] = 0.0;
        field.x.boundary_values[1] = 1.0;

        // y and z components are zero (already initialized)

        let grad = green_gauss_gradient_vector(&field, &mesh);

        // Check that ∂Ux/∂x ≈ 1 for both cells
        assert!(
            (grad[0][0][0] - 1.0).abs() < 1e-12,
            "cell 0 ∂Ux/∂x = {}",
            grad[0][0][0]
        );
        assert!(
            (grad[1][0][0] - 1.0).abs() < 1e-12,
            "cell 1 ∂Ux/∂x = {}",
            grad[1][0][0]
        );

        // All other components should be zero
        for i in 0..mesh.num_cells() {
            assert!(grad[i][0][1].abs() < 1e-12);
            assert!(grad[i][0][2].abs() < 1e-12);
            assert!(grad[i][1][0].abs() < 1e-12);
            assert!(grad[i][1][1].abs() < 1e-12);
            assert!(grad[i][1][2].abs() < 1e-12);
            assert!(grad[i][2][0].abs() < 1e-12);
            assert!(grad[i][2][1].abs() < 1e-12);
            assert!(grad[i][2][2].abs() < 1e-12);
        }
    }

    #[test]
    fn test_par_gradient_linear_field() {
        // Same test as test_gradient_linear_field but using the parallel version
        let mesh = build_two_cell_mesh();
        let mut field = ScalarField::zeros("phi", mesh.num_cells(), mesh.num_boundary_faces());

        field.values[0] = 0.25;
        field.values[1] = 0.75;
        field.boundary_values[0] = 0.0;
        field.boundary_values[1] = 1.0;

        let grad = par_green_gauss_gradient(&field, &mesh);

        assert!(
            (grad[0][0] - 1.0).abs() < 1e-12,
            "cell 0 grad_x = {}",
            grad[0][0]
        );
        assert!(grad[0][1].abs() < 1e-12);
        assert!(grad[0][2].abs() < 1e-12);

        assert!(
            (grad[1][0] - 1.0).abs() < 1e-12,
            "cell 1 grad_x = {}",
            grad[1][0]
        );
        assert!(grad[1][1].abs() < 1e-12);
        assert!(grad[1][2].abs() < 1e-12);
    }

    #[test]
    fn test_par_gradient_constant_field() {
        let mesh = build_two_cell_mesh();
        let mut field = ScalarField::constant("phi", mesh.num_cells(), mesh.num_boundary_faces(), 5.0);
        field.boundary_values[0] = 5.0;
        field.boundary_values[1] = 5.0;

        let grad = par_green_gauss_gradient(&field, &mesh);

        for i in 0..mesh.num_cells() {
            assert!(
                grad[i][0].abs() < 1e-12,
                "cell {i} grad_x should be zero, got {}",
                grad[i][0]
            );
            assert!(grad[i][1].abs() < 1e-12);
            assert!(grad[i][2].abs() < 1e-12);
        }
    }

    #[test]
    fn test_par_gradient_matches_sequential() {
        // Verify that the parallel version produces the same result as sequential
        let mesh = build_two_cell_mesh();
        let mut field = ScalarField::zeros("phi", mesh.num_cells(), mesh.num_boundary_faces());

        field.values[0] = 0.25;
        field.values[1] = 0.75;
        field.boundary_values[0] = 0.0;
        field.boundary_values[1] = 1.0;

        let seq_grad = green_gauss_gradient(&field, &mesh);
        let par_grad = par_green_gauss_gradient(&field, &mesh);

        for i in 0..mesh.num_cells() {
            for j in 0..3 {
                assert!(
                    (seq_grad[i][j] - par_grad[i][j]).abs() < 1e-14,
                    "cell {i} component {j}: sequential = {}, parallel = {}",
                    seq_grad[i][j],
                    par_grad[i][j]
                );
            }
        }
    }
}
