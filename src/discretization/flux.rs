//! Flux computation and Rhie-Chow interpolation for FVM.
//!
//! Provides utilities for computing mass fluxes through mesh faces and
//! the Rhie-Chow momentum interpolation technique for pressure-velocity
//! coupling on collocated meshes.
//!
//! # Rhie-Chow Interpolation
//!
//! On collocated meshes, a naive linear interpolation of velocity to
//! face centers leads to checkerboard pressure oscillations. The
//! Rhie-Chow method corrects this by adding a pressure-gradient
//! correction term to the face velocity:
//!
//! ```text
//! u_f = ū_f − D_f (∇p_f − ∇p̄_f)
//! ```
//!
//! where `ū_f` is the linearly interpolated velocity, `D_f` is the
//! interpolated momentum equation diagonal coefficient, `∇p_f` is the
//! pressure gradient computed directly at the face, and `∇p̄_f` is the
//! linearly interpolated cell-center pressure gradient.
//!
//! # Author
//!
//! Shiyuan

use crate::geometry::Vector3D;
use crate::mesh::Mesh;
use crate::discretization::fvm::{ScalarField, VectorField};

/// Compute the mass flux through each face of the mesh.
///
/// The mass flux through face *f* is:
///
/// ```text
/// F_f = ρ · u_f · S_f
/// ```
///
/// where `u_f` is the velocity interpolated to the face center and `S_f`
/// is the face area vector. For simplicity, density ρ is assumed to be
/// unity (incompressible flow with ρ = 1).
///
/// # Face Interpolation
///
/// - **Internal faces**: arithmetic average of owner and neighbor velocities.
/// - **Boundary faces**: zero flux (slip / symmetry assumption).
///
/// # Arguments
///
/// * `velocity` — the velocity vector field at cell centers
/// * `mesh`     — the computational mesh
///
/// # Returns
///
/// A vector of mass flux values, one per face.
pub fn compute_face_mass_flux(velocity: &VectorField, mesh: &Mesh) -> Vec<f64> {
    let n_faces = mesh.num_faces();
    let mut flux = vec![0.0; n_faces];

    for face in &mesh.faces {
        let sf = face.area_vector;

        if face.is_internal() {
            let owner = face.owner;
            let neighbor = face.neighbor.expect("internal face must have neighbor");

            // Interpolate velocity to face center (arithmetic average)
            let uf_x = 0.5 * (velocity.x.values[owner] + velocity.x.values[neighbor]);
            let uf_y = 0.5 * (velocity.y.values[owner] + velocity.y.values[neighbor]);
            let uf_z = 0.5 * (velocity.z.values[owner] + velocity.z.values[neighbor]);

            let u_f = Vector3D::new(uf_x, uf_y, uf_z);
            let s_f = Vector3D::new(sf[0], sf[1], sf[2]);
            flux[face.index] = u_f.dot(&s_f);
        } else {
            // Boundary face: zero flux by default
            flux[face.index] = 0.0;
        }
    }

    flux
}

/// Rhie-Chow momentum interpolation for pressure-velocity coupling.
///
/// Computes corrected face mass fluxes that prevent checkerboard
/// pressure oscillations on collocated meshes. The correction adds
/// a pressure-gradient balancing term:
///
/// ```text
/// F_f = ρ (ū_f · S_f) − D_f ((∇p)_f − (∇p̄)_f) · S_f
/// ```
///
/// where:
/// - `ū_f` is the linearly interpolated velocity at the face
/// - `D_f` is the interpolated diagonal coefficient of the momentum equation
///   (approximated here as the cell volume for simplicity)
/// - `(∇p)_f` is the pressure gradient computed directly at the face
///   using owner/neighbor cell pressures
/// - `(∇p̄)_f` is the linearly interpolated cell-center pressure gradient
///
/// # Arguments
///
/// * `pressure` — the pressure scalar field at cell centers
/// * `velocity` — the velocity vector field at cell centers
/// * `mesh`     — the computational mesh
///
/// # Returns
///
/// A vector of corrected mass flux values, one per face.
pub fn rhie_chow_interpolation(
    pressure: &ScalarField,
    velocity: &VectorField,
    mesh: &Mesh,
) -> Vec<f64> {
    let n_faces = mesh.num_faces();
    let n_cells = mesh.num_cells();

    // Step 1: Compute cell-center pressure gradients (Green-Gauss style)
    let mut cell_grad_p: Vec<Vector3D> = vec![Vector3D::zero(); n_cells];

    let boundary_indices = build_boundary_index_map(mesh);

    for face in &mesh.faces {
        let sf = face.area_vector;
        let s_f = Vector3D::new(sf[0], sf[1], sf[2]);

        if face.is_internal() {
            let owner = face.owner;
            let neighbor = face.neighbor.expect("internal face must have neighbor");

            // Face-interpolated pressure (average)
            let pf = 0.5 * (pressure.values[owner] + pressure.values[neighbor]);

            // Accumulate gradient contribution
            cell_grad_p[owner] = cell_grad_p[owner] + s_f * pf;
            cell_grad_p[neighbor] = cell_grad_p[neighbor] - s_f * pf;
        } else {
            // Boundary face: use boundary pressure value
            let bidx = boundary_indices[face.index];
            let pf = pressure.boundary_values[bidx];

            let owner = face.owner;
            cell_grad_p[owner] = cell_grad_p[owner] + s_f * pf;
        }
    }

    // Divide by cell volume
    for (i, cell) in mesh.cells.iter().enumerate() {
        if cell.volume.abs() > 1e-30 {
            cell_grad_p[i] = cell_grad_p[i] / cell.volume;
        }
    }

    // Step 2: Compute Rhie-Chow corrected fluxes
    let mut flux = vec![0.0; n_faces];

    for face in &mesh.faces {
        let sf = face.area_vector;
        let s_f = Vector3D::new(sf[0], sf[1], sf[2]);

        if face.is_internal() {
            let owner = face.owner;
            let neighbor = face.neighbor.expect("internal face must have neighbor");

            // Linearly interpolated velocity at face
            let uf_x = 0.5 * (velocity.x.values[owner] + velocity.x.values[neighbor]);
            let uf_y = 0.5 * (velocity.y.values[owner] + velocity.y.values[neighbor]);
            let uf_z = 0.5 * (velocity.z.values[owner] + velocity.z.values[neighbor]);
            let u_bar_f = Vector3D::new(uf_x, uf_y, uf_z);

            // Standard mass flux from interpolated velocity
            let flux_u = u_bar_f.dot(&s_f);

            // D_f: interpolated diagonal coefficient (use cell volume as proxy)
            let d_owner = mesh.cells[owner].volume;
            let d_neighbor = mesh.cells[neighbor].volume;
            let d_f = 0.5 * (d_owner + d_neighbor);

            // Direct pressure gradient at face: (p_N - p_O) / |d_ON|
            let co = mesh.cells[owner].center;
            let cn = mesh.cells[neighbor].center;
            let dx = cn[0] - co[0];
            let dy = cn[1] - co[1];
            let dz = cn[2] - co[2];
            let d_on = (dx * dx + dy * dy + dz * dz).sqrt();
            let dp_direct = if d_on > 1e-30 {
                (pressure.values[neighbor] - pressure.values[owner]) / d_on
            } else {
                0.0
            };

            // Interpolated pressure gradient at face
            let grad_p_bar_f = Vector3D::new(
                0.5 * (cell_grad_p[owner].x + cell_grad_p[neighbor].x),
                0.5 * (cell_grad_p[owner].y + cell_grad_p[neighbor].y),
                0.5 * (cell_grad_p[owner].z + cell_grad_p[neighbor].z),
            );

            // Correction: D_f * (direct_grad_p - interpolated_grad_p) · S_f
            let s_f_norm = s_f.norm();
            let face_normal = if s_f_norm > 1e-30 {
                s_f / s_f_norm
            } else {
                Vector3D::zero()
            };
            let dp_direct_vec = face_normal * dp_direct;
            let correction = d_f * (dp_direct_vec - grad_p_bar_f).dot(&s_f);

            flux[face.index] = flux_u - correction;
        } else {
            // Boundary face: zero flux (or could use boundary velocity)
            flux[face.index] = 0.0;
        }
    }

    flux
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

    /// Build a simple 3-cell 1D mesh along the x-axis.
    ///
    /// ```text
    /// | cell0 | cell1 | cell2 |
    /// x=0   x=1/3  x=2/3  x=1
    /// ```
    fn build_three_cell_mesh() -> Mesh {
        let vol = 1.0 / 3.0;

        let nodes = vec![
            Node::new(0, [0.0, 0.0, 0.0]),
            Node::new(1, [1.0 / 3.0, 0.0, 0.0]),
            Node::new(2, [2.0 / 3.0, 0.0, 0.0]),
            Node::new(3, [1.0, 0.0, 0.0]),
        ];

        // Face 0: left boundary
        let f0 = Face::new(0, 0, None, [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], vec![0]);

        // Face 1: internal between cell 0 and cell 1
        let f1 = Face::new(1, 0, Some(1), [1.0, 0.0, 0.0], [1.0 / 3.0, 0.0, 0.0], vec![1]);

        // Face 2: internal between cell 1 and cell 2
        let f2 = Face::new(2, 1, Some(2), [1.0, 0.0, 0.0], [2.0 / 3.0, 0.0, 0.0], vec![2]);

        // Face 3: right boundary
        let f3 = Face::new(3, 2, None, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], vec![3]);

        let c0 = Cell::new(0, [vol / 2.0, 0.0, 0.0], vol, vec![0, 1], vec![1], vec![0, 1]);
        let c1 = Cell::new(1, [0.5, 0.0, 0.0], vol, vec![1, 2], vec![0, 2], vec![1, 2]);
        let c2 = Cell::new(2, [1.0 - vol / 2.0, 0.0, 0.0], vol, vec![2, 3], vec![1], vec![2, 3]);

        Mesh {
            nodes,
            faces: vec![f0, f1, f2, f3],
            cells: vec![c0, c1, c2],
            boundary_patches: vec![
                BoundaryPatch::new("left".to_string(), vec![0], BoundaryType::Wall),
                BoundaryPatch::new("right".to_string(), vec![3], BoundaryType::Wall),
            ],
            dimension: 1,
        }
    }

    #[test]
    fn test_face_mass_flux_uniform_flow() {
        let mesh = build_three_cell_mesh();
        let velocity = VectorField::constant("U", mesh.num_cells(), mesh.num_boundary_faces(), 1.0, 0.0, 0.0);

        let flux = compute_face_mass_flux(&velocity, &mesh);

        // Internal face 1: u_f = (1,0,0), S_f = (1,0,0) => flux = 1.0
        assert!(
            (flux[1] - 1.0).abs() < 1e-12,
            "face 1 flux = {}",
            flux[1]
        );

        // Internal face 2: u_f = (1,0,0), S_f = (1,0,0) => flux = 1.0
        assert!(
            (flux[2] - 1.0).abs() < 1e-12,
            "face 2 flux = {}",
            flux[2]
        );

        // Boundary faces: flux = 0
        assert!(flux[0].abs() < 1e-12);
        assert!(flux[3].abs() < 1e-12);
    }

    #[test]
    fn test_rhie_chow_linear_pressure() {
        // Linear pressure p = x should produce minimal correction
        // because the cell-center gradient and face gradient agree
        let mesh = build_three_cell_mesh();
        let velocity = VectorField::constant("U", mesh.num_cells(), mesh.num_boundary_faces(), 1.0, 0.0, 0.0);

        let mut pressure = ScalarField::zeros("p", mesh.num_cells(), mesh.num_boundary_faces());
        // Cell centers at x ≈ 1/6, 1/2, 5/6
        pressure.values[0] = 1.0 / 6.0;
        pressure.values[1] = 0.5;
        pressure.values[2] = 5.0 / 6.0;
        // Boundary values
        pressure.boundary_values[0] = 0.0;   // left
        pressure.boundary_values[1] = 1.0;   // right

        let flux = rhie_chow_interpolation(&pressure, &velocity, &mesh);

        // For a linear pressure field, the Rhie-Chow correction should be
        // approximately zero, so the flux should be close to the standard
        // interpolated velocity flux.
        // Internal face 1: standard flux = 1.0
        assert!(
            (flux[1] - 1.0).abs() < 0.05,
            "face 1 flux = {} (expected ~1.0)",
            flux[1]
        );
        // Internal face 2: standard flux = 1.0
        assert!(
            (flux[2] - 1.0).abs() < 0.05,
            "face 2 flux = {} (expected ~1.0)",
            flux[2]
        );
    }
}
