//! Convection discretization schemes for FVM.
//!
//! Provides first-order upwind and second-order upwind (SOU) convection
//! schemes. These schemes discretize the convective term
//!
//! ```text
//! ∇ · (ρ u φ)
//! ```
//!
//! by computing face fluxes of the transported scalar φ.
//!
//! # First-Order Upwind
//!
//! The upwind scheme uses the value from the upstream cell:
//!
//! ```text
//! φ_f = φ_O   if F_f ≥ 0  (flow from owner to neighbor)
//! φ_f = φ_N   if F_f < 0  (flow from neighbor to owner)
//! ```
//!
//! This scheme is unconditionally stable but introduces numerical diffusion.
//!
//! # Second-Order Upwind
//!
//! The second-order upwind scheme reconstructs the face value using
//! the cell-center value plus a gradient correction:
//!
//! ```text
//! φ_f = φ_C + ∇φ_C · (r_f − r_C)
//! ```
//!
//! where `C` is the upwind cell, `r_f` is the face center position,
//! and `r_C` is the upwind cell center position.
//!
//! # Author
//!
//! Shiyuan

use crate::mesh::Mesh;
use crate::discretization::fvm::{LinearSystem, ScalarField};

/// First-order upwind convection scheme.
///
/// Discretizes the convective term using the upwind value at each face,
/// producing a linear system **A · φ = b** where **A** contains the
/// convection coefficients and **b** contains boundary contributions.
///
/// # Arguments
///
/// * `field` — the scalar field being convected (used for boundary values)
/// * `flux`  — mass flux through each face (positive = owner → neighbor)
/// * `mesh`  — the computational mesh
///
/// # Returns
///
/// A [`LinearSystem`] of size `num_cells` representing the discretized
/// convection operator.
pub fn upwind_convection(field: &ScalarField, flux: &[f64], mesh: &Mesh) -> LinearSystem {
    let n_cells = mesh.num_cells();
    let mut system = LinearSystem::new(n_cells);

    // Build boundary face -> boundary value index mapping
    let boundary_indices = build_boundary_index_map(mesh);

    for face in &mesh.faces {
        let f = flux[face.index];

        if face.is_internal() {
            let owner = face.owner;
            let neighbor = face.neighbor.expect("internal face must have neighbor");

            if f >= 0.0 {
                // Flow from owner to neighbor: upwind is owner
                system.matrix.add_entry(owner, owner, f);
                system.matrix.add_entry(neighbor, owner, -f);
            } else {
                // Flow from neighbor to owner: upwind is neighbor
                system.matrix.add_entry(neighbor, neighbor, -f);
                system.matrix.add_entry(owner, neighbor, f);
            }
        } else {
            // Boundary face
            let owner = face.owner;
            let bidx = boundary_indices[face.index];

            if f >= 0.0 {
                // Outflow: upwind is owner cell
                system.matrix.add_entry(owner, owner, f);
            } else {
                // Inflow: use boundary value, contributes to RHS
                system.matrix.add_entry(owner, owner, 0.0); // ensure diagonal exists
                system.rhs[owner] -= f * field.boundary_values[bidx];
            }
        }
    }

    system.matrix.finalize();
    system
}

/// Second-order upwind convection scheme.
///
/// Uses gradient reconstruction to achieve second-order accuracy:
///
/// ```text
/// φ_f = φ_upwind + ∇φ_upwind · (r_f − r_upwind)
/// ```
///
/// # Arguments
///
/// * `field`    — the scalar field being convected (used for boundary values)
/// * `flux`     — mass flux through each face
/// * `gradient` — pre-computed gradient of the field at each cell center
/// * `mesh`     — the computational mesh
///
/// # Returns
///
/// A [`LinearSystem`] of size `num_cells`.
pub fn second_order_upwind_convection(
    field: &ScalarField,
    flux: &[f64],
    gradient: &[[f64; 3]],
    mesh: &Mesh,
) -> LinearSystem {
    let n_cells = mesh.num_cells();
    let mut system = LinearSystem::new(n_cells);

    let boundary_indices = build_boundary_index_map(mesh);

    for face in &mesh.faces {
        let f = flux[face.index];

        if face.is_internal() {
            let owner = face.owner;
            let neighbor = face.neighbor.expect("internal face must have neighbor");

            // Compute the correction vectors: r_f - r_C for owner and neighbor
            let rf = face.center;
            let ro = mesh.cells[owner].center;
            let rn = mesh.cells[neighbor].center;

            if f >= 0.0 {
                // Upwind cell is owner
                // φ_f = φ_O + ∇φ_O · (r_f − r_O)
                let grad_o = gradient[owner];

                // Base upwind contribution
                system.matrix.add_entry(owner, owner, f);
                system.matrix.add_entry(neighbor, owner, -f);

                // Gradient correction: f * ∇φ_O · dr_owner
                // The gradient correction adds extra terms to the matrix.
                // In the deferred correction approach, the gradient correction
                // is computed from the current field values and added to the RHS.
                let dr: [f64; 3] = [
                    rf[0] - ro[0],
                    rf[1] - ro[1],
                    rf[2] - ro[2],
                ];
                let correction = f * (grad_o[0] * dr[0] + grad_o[1] * dr[1] + grad_o[2] * dr[2]);

                // Add gradient correction as deferred source to RHS
                // This is evaluated using current field values
                add_gradient_correction_internal(
                    &mut system,
                    owner,
                    neighbor,
                    correction,
                    mesh,
                );
            } else {
                // Upwind cell is neighbor
                let grad_n = gradient[neighbor];

                // Base upwind contribution
                system.matrix.add_entry(neighbor, neighbor, -f);
                system.matrix.add_entry(owner, neighbor, f);

                let dr: [f64; 3] = [
                    rf[0] - rn[0],
                    rf[1] - rn[1],
                    rf[2] - rn[2],
                ];
                let correction = (-f) * (grad_n[0] * dr[0] + grad_n[1] * dr[1] + grad_n[2] * dr[2]);

                add_gradient_correction_internal(
                    &mut system,
                    neighbor,
                    owner,
                    correction,
                    mesh,
                );
            }
        } else {
            // Boundary face
            let owner = face.owner;
            let bidx = boundary_indices[face.index];

            if f >= 0.0 {
                // Outflow: use upwind (owner) with gradient correction
                let rf = face.center;
                let ro = mesh.cells[owner].center;
                let grad_o = gradient[owner];

                system.matrix.add_entry(owner, owner, f);

                // Gradient correction for outflow boundary
                let dr: [f64; 3] = [
                    rf[0] - ro[0],
                    rf[1] - ro[1],
                    rf[2] - ro[2],
                ];
                let correction = f * (grad_o[0] * dr[0] + grad_o[1] * dr[1] + grad_o[2] * dr[2]);
                // Deferred correction added to RHS
                system.rhs[owner] += correction;
            } else {
                // Inflow: use boundary value
                system.rhs[owner] -= f * field.boundary_values[bidx];
            }
        }
    }

    system.matrix.finalize();
    system
}

/// Add gradient correction terms for an internal face.
///
/// In the deferred correction approach, the second-order correction
/// is computed from the current field values and added to the RHS.
/// The base first-order upwind is kept in the matrix for stability.
fn add_gradient_correction_internal(
    system: &mut LinearSystem,
    _upwind: usize,
    _downwind: usize,
    correction: f64,
    _mesh: &Mesh,
) {
    // In the deferred correction approach, the gradient correction
    // is added to the RHS. The matrix retains the first-order upwind
    // coefficients for diagonal dominance and stability.
    //
    // The correction term represents:
    //   F_f * (∇φ_upwind · (r_f - r_upwind))
    // which is evaluated using the current field values and added
    // as a source term.
    //
    // Note: In a full iterative solver, this correction would be
    // re-evaluated at each iteration using updated field values.
    // For the initial system setup, we add it to the RHS.
    system.rhs[_upwind] += correction;
    system.rhs[_downwind] -= correction;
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

    /// Build a 2-cell 1D mesh for convection testing.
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
                BoundaryPatch::new("left".to_string(), vec![0], BoundaryType::VelocityInlet),
                BoundaryPatch::new("right".to_string(), vec![2], BoundaryType::Outflow),
            ],
            dimension: 1,
        }
    }

    #[test]
    fn test_upwind_convection_positive_flux() {
        let mesh = build_two_cell_mesh();
        let field = ScalarField::constant("phi", 2, 2, 1.0);

        // Positive flux: flow from owner to neighbor
        let flux = vec![0.0, 1.0, 1.0]; // boundary faces have zero flux

        let system = upwind_convection(&field, &flux, &mesh);

        // For face 1 (internal, flux=1.0, positive):
        //   owner=0, neighbor=1
        //   A[0,0] += 1.0, A[1,0] += -1.0
        // For face 2 (boundary, flux=1.0, positive):
        //   owner=1
        //   A[1,1] += 1.0

        let a00 = system.matrix.get(0, 0).expect("A[0,0] should exist");
        let a10 = system.matrix.get(1, 0).expect("A[1,0] should exist");
        let a11 = system.matrix.get(1, 1).expect("A[1,1] should exist");

        assert!((a00 - 1.0).abs() < 1e-14, "A[0,0] = {a00}");
        assert!((a10 - (-1.0)).abs() < 1e-14, "A[1,0] = {a10}");
        assert!((a11 - 1.0).abs() < 1e-14, "A[1,1] = {a11}");
    }

    #[test]
    fn test_upwind_convection_negative_flux() {
        let mesh = build_two_cell_mesh();
        let field = ScalarField::constant("phi", 2, 2, 1.0);

        // Negative flux on internal face: flow from neighbor to owner
        let flux = vec![0.0, -1.0, 0.0];

        let system = upwind_convection(&field, &flux, &mesh);

        // For face 1 (internal, flux=-1.0, negative):
        //   upwind is neighbor=1
        //   A[1,1] += -(-1.0) = 1.0
        //   A[0,1] += (-1.0) = -1.0

        let a01 = system.matrix.get(0, 1).expect("A[0,1] should exist");
        let a11 = system.matrix.get(1, 1).expect("A[1,1] should exist");

        assert!((a01 - (-1.0)).abs() < 1e-14, "A[0,1] = {a01}");
        assert!((a11 - 1.0).abs() < 1e-14, "A[1,1] = {a11}");
    }

    #[test]
    fn test_upwind_convection_inflow_boundary() {
        let mesh = build_two_cell_mesh();
        let mut field = ScalarField::constant("phi", 2, 2, 0.0);
        field.boundary_values[0] = 5.0; // left boundary value

        // Negative flux on left boundary: inflow
        let flux = vec![-1.0, 0.5, 0.5];

        let system = upwind_convection(&field, &flux, &mesh);

        // Left boundary face 0: flux=-1.0 (inflow)
        //   rhs[0] -= (-1.0) * 5.0 = 5.0
        assert!(
            (system.rhs[0] - 5.0).abs() < 1e-14,
            "rhs[0] = {}",
            system.rhs[0]
        );
    }

    #[test]
    fn test_second_order_upwind_returns_valid_system() {
        let mesh = build_two_cell_mesh();
        let field = ScalarField::constant("phi", 2, 2, 1.0);
        let flux = vec![0.0, 1.0, 1.0];
        let gradient = vec![[0.0; 3]; 2]; // zero gradient for constant field

        let system = second_order_upwind_convection(&field, &flux, &gradient, &mesh);

        assert!(system.matrix.is_finalized());
        assert_eq!(system.rhs.len(), 2);
    }
}
