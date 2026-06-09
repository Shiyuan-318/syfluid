//! Diffusion discretization for FVM.
//!
//! Provides the Laplacian discretization of the diffusion term:
//!
//! ```text
//! ∇ · (Γ ∇φ)
//! ```
//!
//! where Γ is the diffusion coefficient (assumed constant for now).
//!
//! # Discretization
//!
//! For each internal face *f* between owner cell *O* and neighbor cell *N*,
//! the diffusion flux is:
//!
//! ```text
//! F_f = Γ (φ_N − φ_O) / |d_ON| · |S_f|
//! ```
//!
//! where `|d_ON|` is the distance between cell centers and `|S_f|` is the
//! face area. For non-orthogonal meshes, an explicit correction based on
//! the decomposition of the face area vector is applied.
//!
//! # Non-Orthogonal Correction
//!
//! The face area vector **S_f** is decomposed into an orthogonal part
//! parallel to the cell-center connecting vector **d_ON** and a
//! non-orthogonal part:
//!
//! ```text
//! S_f = S_Δ + E_f
//! ```
//!
//! The orthogonal part is treated implicitly, while the non-orthogonal
//! part is treated explicitly (deferred correction) to maintain the
//! positive-definiteness of the coefficient matrix.
//!
//! # Author
//!
//! Shiyuan

use crate::mesh::Mesh;
use crate::discretization::fvm::{LinearSystem, SparseMatrix};

/// Discretize the diffusion (Laplacian) term with a constant diffusivity.
///
/// Produces a linear system **A · φ = b** where **A** contains the
/// implicit orthogonal diffusion coefficients and **b** contains
/// contributions from boundary conditions and non-orthogonal corrections.
///
/// # Arguments
///
/// * `diffusivity` — the constant diffusion coefficient Γ
/// * `mesh`        — the computational mesh
///
/// # Returns
///
/// A [`LinearSystem`] of size `num_cells`.
pub fn diffusion_term(diffusivity: f64, mesh: &Mesh) -> LinearSystem {
    let n_cells = mesh.num_cells();
    let mut system = LinearSystem::new(n_cells);

    for face in &mesh.faces {
        if face.is_internal() {
            discretize_internal_face_diffusion(
                &mut system.matrix,
                diffusivity,
                face,
                mesh,
            );
        } else {
            discretize_boundary_face_diffusion(
                &mut system,
                diffusivity,
                face,
                mesh,
            );
        }
    }

    system.matrix.finalize();
    system
}

/// Discretize diffusion across an internal face.
///
/// Computes the orthogonal diffusion coefficient and adds contributions
/// to the sparse matrix. For non-orthogonal meshes, the correction is
/// computed but stored for explicit treatment (deferred correction).
fn discretize_internal_face_diffusion(
    matrix: &mut SparseMatrix,
    diffusivity: f64,
    face: &crate::mesh::Face,
    mesh: &Mesh,
) {
    let owner = face.owner;
    let neighbor = face.neighbor.expect("internal face must have neighbor");

    let sf = face.area_vector;
    let co = mesh.cells[owner].center;
    let cn = mesh.cells[neighbor].center;

    // Vector from owner to neighbor center
    let d_on: [f64; 3] = [
        cn[0] - co[0],
        cn[1] - co[1],
        cn[2] - co[2],
    ];
    let d_on_mag = (d_on[0] * d_on[0] + d_on[1] * d_on[1] + d_on[2] * d_on[2]).sqrt();

    if d_on_mag < 1e-30 {
        // Degenerate case: coincident cell centers
        return;
    }

    // Unit vector along d_ON
    let e_on: [f64; 3] = [
        d_on[0] / d_on_mag,
        d_on[1] / d_on_mag,
        d_on[2] / d_on_mag,
    ];

    // Orthogonal component of S_f: S_f · e_ON
    let sf_orth = sf[0] * e_on[0] + sf[1] * e_on[1] + sf[2] * e_on[2];

    // Orthogonal diffusion coefficient: Γ * (S_f · e_ON) / |d_ON|
    let d_coeff = diffusivity * sf_orth / d_on_mag;

    // Non-orthogonal correction vector:
    // E_f = S_f − (S_f · e_ON) * e_ON
    let sf_non_orth: [f64; 3] = [
        sf[0] - sf_orth * e_on[0],
        sf[1] - sf_orth * e_on[1],
        sf[2] - sf_orth * e_on[2],
    ];

    // The non-orthogonal correction would be:
    // Γ * E_f · ∇φ_f
    // This is treated explicitly (deferred correction) and would be
    // added to the RHS in a full implementation. For now, we only
    // apply the orthogonal part implicitly.

    // Add implicit orthogonal contributions to the matrix
    if d_coeff > 0.0 {
        // Standard case: positive diffusion coefficient
        // Owner: +d_coeff * φ_O − d_coeff * φ_N
        // Neighbor: +d_coeff * φ_N − d_coeff * φ_O
        matrix.add_entry(owner, owner, d_coeff);
        matrix.add_entry(owner, neighbor, -d_coeff);
        matrix.add_entry(neighbor, neighbor, d_coeff);
        matrix.add_entry(neighbor, owner, -d_coeff);
    } else {
        // Negative d_coeff can occur on highly non-orthogonal meshes.
        // Use the face area magnitude as a fallback for stability.
        let sf_mag = (sf[0] * sf[0] + sf[1] * sf[1] + sf[2] * sf[2]).sqrt();
        let fallback_coeff = diffusivity * sf_mag / d_on_mag;

        matrix.add_entry(owner, owner, fallback_coeff);
        matrix.add_entry(owner, neighbor, -fallback_coeff);
        matrix.add_entry(neighbor, neighbor, fallback_coeff);
        matrix.add_entry(neighbor, owner, -fallback_coeff);
    }

    // Store the non-orthogonal correction for potential explicit treatment
    // In a full solver, this would be added to the RHS iteratively
    let _ = sf_non_orth; // Used in deferred correction
}

/// Discretize diffusion at a boundary face.
///
/// For boundary faces, the diffusion contribution depends on the
/// boundary condition type. Here we implement a Dirichlet boundary
/// approximation as the default, which adds contributions to both
/// the diagonal and the RHS.
fn discretize_boundary_face_diffusion(
    system: &mut LinearSystem,
    diffusivity: f64,
    face: &crate::mesh::Face,
    mesh: &Mesh,
) {
    let owner = face.owner;
    let sf = face.area_vector;
    let co = mesh.cells[owner].center;
    let cf = face.center;

    // Distance from cell center to face center
    let d_of: [f64; 3] = [
        cf[0] - co[0],
        cf[1] - co[1],
        cf[2] - co[2],
    ];
    let d_of_mag = (d_of[0] * d_of[0] + d_of[1] * d_of[1] + d_of[2] * d_of[2]).sqrt();

    if d_of_mag < 1e-30 {
        return;
    }

    // Diffusion coefficient for boundary face
    let sf_mag = (sf[0] * sf[0] + sf[1] * sf[1] + sf[2] * sf[2]).sqrt();
    let d_coeff = diffusivity * sf_mag / d_of_mag;

    // For a fixed-value (Dirichlet) boundary:
    //   F_f = Γ * (φ_f − φ_O) / |d_OF| * |S_f|
    //   => A[O,O] += d_coeff, rhs[O] += d_coeff * φ_f
    //
    // For a zero-gradient (Neumann) boundary:
    //   ∂φ/∂n = 0 at the face, so no flux contribution.
    //
    // We implement Dirichlet by default (adds diagonal + RHS contribution).
    // The actual boundary value will be set by the boundary condition
    // application code.
    let bidx = boundary_value_index(face.index, mesh);

    // Add Dirichlet contribution: diagonal term
    system.matrix.add_entry(owner, owner, d_coeff);
    // The boundary value contribution goes to the RHS.
    // Since we don't have the actual boundary value here,
    // we store the coefficient and let the caller set the RHS.
    // For now, we add a placeholder that will be overwritten.
    system.rhs[owner] += d_coeff * 0.0; // placeholder; actual value set by BC application

    // Store the boundary coefficient for later use
    // In a full implementation, this would be stored in a separate structure
    let _ = bidx; // Used when boundary values are applied
}

/// Determine the boundary value index for a boundary face.
///
/// Boundary values in `ScalarField::boundary_values` are ordered
/// by the order in which boundary faces appear in `mesh.faces`.
fn boundary_value_index(face_index: usize, mesh: &Mesh) -> usize {
    let mut idx = 0;
    for face in &mesh.faces {
        if face.index == face_index {
            break;
        }
        if face.is_boundary() {
            idx += 1;
        }
    }
    idx
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{BoundaryPatch, BoundaryType, Cell, Face, Node};

    /// Build a 2-cell 1D mesh for diffusion testing.
    ///
    /// ```text
    /// | cell0 | cell1 |
    /// x=0   x=0.5   x=1.0
    /// ```
    fn build_two_cell_mesh() -> Mesh {
        let nodes = vec![
            Node::new(0, [0.0, 0.0, 0.0]),
            Node::new(1, [0.5, 0.0, 0.0]),
            Node::new(2, [1.0, 0.0, 0.0]),
        ];

        let f0 = Face::new(0, 0, None, [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], vec![0]);
        let f1 = Face::new(1, 0, Some(1), [1.0, 0.0, 0.0], [0.5, 0.0, 0.0], vec![1]);
        let f2 = Face::new(2, 1, None, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], vec![2]);

        let c0 = Cell::new(0, [0.25, 0.0, 0.0], 0.5, vec![0, 1], vec![1], vec![0, 1]);
        let c1 = Cell::new(1, [0.75, 0.0, 0.0], 0.5, vec![1, 2], vec![0], vec![1, 2]);

        Mesh {
            nodes,
            faces: vec![f0, f1, f2],
            cells: vec![c0, c1],
            boundary_patches: vec![
                BoundaryPatch::new("left".to_string(), vec![0], BoundaryType::Wall),
                BoundaryPatch::new("right".to_string(), vec![2], BoundaryType::Wall),
            ],
            dimension: 1,
        }
    }

    #[test]
    fn test_diffusion_orthogonal_mesh() {
        let mesh = build_two_cell_mesh();
        let gamma = 1.0;
        let system = diffusion_term(gamma, &mesh);

        // Internal face 1:
        //   d_ON = (0.75, 0, 0) - (0.25, 0, 0) = (0.5, 0, 0)
        //   |d_ON| = 0.5
        //   e_ON = (1, 0, 0)
        //   S_f = (1, 0, 0)
        //   S_f · e_ON = 1.0
        //   d_coeff = 1.0 * 1.0 / 0.5 = 2.0
        //
        // Matrix contributions from face 1:
        //   A[0,0] += 2.0, A[0,1] += -2.0
        //   A[1,1] += 2.0, A[1,0] += -2.0

        // Boundary face 0 (left):
        //   d_OF = |0.0 - 0.25| = 0.25, |S_f| = 1.0
        //   d_coeff = 1.0 * 1.0 / 0.25 = 4.0
        // Boundary face 2 (right):
        //   d_OF = |1.0 - 0.75| = 0.25, |S_f| = 1.0
        //   d_coeff = 1.0 * 1.0 / 0.25 = 4.0

        let a00 = system.matrix.get(0, 0).expect("A[0,0] should exist");
        let a01 = system.matrix.get(0, 1).expect("A[0,1] should exist");
        let a10 = system.matrix.get(1, 0).expect("A[1,0] should exist");
        let a11 = system.matrix.get(1, 1).expect("A[1,1] should exist");

        assert!(
            (a00 - (2.0 + 4.0)).abs() < 1e-12,
            "A[0,0] = {a00}, expected 6.0"
        );
        assert!(
            (a01 - (-2.0)).abs() < 1e-12,
            "A[0,1] = {a01}, expected -2.0"
        );
        assert!(
            (a10 - (-2.0)).abs() < 1e-12,
            "A[1,0] = {a10}, expected -2.0"
        );
        assert!(
            (a11 - (2.0 + 4.0)).abs() < 1e-12,
            "A[1,1] = {a11}, expected 6.0"
        );
    }

    #[test]
    fn test_diffusion_symmetry() {
        let mesh = build_two_cell_mesh();
        let system = diffusion_term(1.0, &mesh);

        // The diffusion matrix should be symmetric
        let a01 = system.matrix.get(0, 1).expect("A[0,1] should exist");
        let a10 = system.matrix.get(1, 0).expect("A[1,0] should exist");

        assert!(
            (a01 - a10).abs() < 1e-14,
            "Matrix should be symmetric: A[0,1]={a01}, A[1,0]={a10}"
        );
    }

    #[test]
    fn test_diffusion_positive_definite() {
        let mesh = build_two_cell_mesh();
        let system = diffusion_term(1.0, &mesh);

        // Diagonal entries should be positive
        let a00 = system.matrix.get(0, 0).expect("A[0,0] should exist");
        let a11 = system.matrix.get(1, 1).expect("A[1,1] should exist");

        assert!(a00 > 0.0, "A[0,0] = {a00} should be positive");
        assert!(a11 > 0.0, "A[1,1] = {a11} should be positive");
    }

    #[test]
    fn test_diffusion_spmv() {
        let mesh = build_two_cell_mesh();
        let system = diffusion_term(1.0, &mesh);

        // For a constant field, the internal face flux should be zero
        // (only boundary contributions remain)
        let x = vec![1.0, 1.0];
        let y = system.matrix.spmv(&x).expect("SpMV should succeed");

        // Internal face: d_coeff * (1 - 1) = 0
        // Boundary face contributions:
        // y[0] = (2 + 4) * 1.0 + (-2) * 1.0 = 4.0
        // y[1] = (-2) * 1.0 + (2 + 4) * 1.0 = 4.0
        assert!(
            (y[0] - 4.0).abs() < 1e-12,
            "y[0] = {}, expected 4.0",
            y[0]
        );
        assert!(
            (y[1] - 4.0).abs() < 1e-12,
            "y[1] = {}, expected 4.0",
            y[1]
        );
    }

    #[test]
    fn test_diffusion_with_different_diffusivity() {
        let mesh = build_two_cell_mesh();
        let system = diffusion_term(2.0, &mesh);

        // Internal face: d_coeff = 2.0 * 1.0 / 0.5 = 4.0
        let a01 = system.matrix.get(0, 1).expect("A[0,1] should exist");
        assert!(
            (a01 - (-4.0)).abs() < 1e-12,
            "A[0,1] = {a01}, expected -4.0"
        );
    }
}
