//! Force and moment computation on boundary patches.
//!
//! Computes pressure and viscous forces and moments acting on a named
//! boundary patch, along with aerodynamic coefficients (lift, drag,
//! moment).
//!
//! # Force Computation
//!
//! The pressure force on a boundary face is:
//!
//! ```text
//! F_p = -p · A · n
//! ```
//!
//! where `p` is the pressure at the face, `A` is the face area,
//! and `n` is the outward unit normal.
//!
//! The viscous force on a boundary face uses the wall shear stress
//! approximation:
//!
//! ```text
//! F_v = -μ · (|U| / d) · A · û
//! ```
//!
//! where `μ` is the dynamic viscosity, `|U|` is the velocity magnitude
//! at the cell center, `d` is the distance from the cell center to the
//! face center, and `û` is the unit velocity direction.
//!
//! # Author
//!
//! Shiyuan

use crate::discretization::fvm::{ScalarField, VectorField};
use crate::material::fluid::Fluid;
use crate::mesh::Mesh;

/// Result of force and moment computation on a boundary patch.
#[derive(Debug, Clone)]
pub struct ForceResult {
    /// Pressure force vector [Fx, Fy, Fz].
    pub pressure_force: [f64; 3],
    /// Viscous force vector [Fx, Fy, Fz].
    pub viscous_force: [f64; 3],
    /// Total force vector (pressure + viscous).
    pub total_force: [f64; 3],
    /// Pressure moment vector [Mx, My, Mz] about the moment center.
    pub pressure_moment: [f64; 3],
    /// Viscous moment vector [Mx, My, Mz] about the moment center.
    pub viscous_moment: [f64; 3],
    /// Total moment vector (pressure + viscous) about the moment center.
    pub total_moment: [f64; 3],
    /// Lift coefficient (C_L = F_lift / (0.5 · ρ · V² · A_ref)).
    pub lift_coefficient: f64,
    /// Drag coefficient (C_D = F_drag / (0.5 · ρ · V² · A_ref)).
    pub drag_coefficient: f64,
    /// Moment coefficient (C_M = M / (0.5 · ρ · V² · A_ref · L_ref)).
    pub moment_coefficient: f64,
}

impl Default for ForceResult {
    fn default() -> Self {
        Self {
            pressure_force: [0.0; 3],
            viscous_force: [0.0; 3],
            total_force: [0.0; 3],
            pressure_moment: [0.0; 3],
            viscous_moment: [0.0; 3],
            total_moment: [0.0; 3],
            lift_coefficient: 0.0,
            drag_coefficient: 0.0,
            moment_coefficient: 0.0,
        }
    }
}

/// Computes forces and moments on a named boundary patch.
///
/// # Arguments
///
/// * `mesh`              - The computational mesh.
/// * `pressure`          - The pressure field (per-cell scalar values).
/// * `velocity`          - The velocity field (per-cell vector values).
/// * `fluid`             - Fluid material properties.
/// * `patch_name`        - Name of the boundary patch to compute forces on.
/// * `reference_area`    - Reference area for coefficient normalization (m²).
/// * `reference_length`  - Reference length for moment coefficient normalization (m).
/// * `reference_velocity`- Reference velocity for coefficient normalization (m/s).
/// * `moment_center`     - Point about which moments are computed [x, y, z].
///
/// # Returns
///
/// A [`ForceResult`] containing all force/moment components and aerodynamic
/// coefficients. If the patch is not found, returns a zero-initialized result.
pub fn compute_forces(
    mesh: &Mesh,
    pressure: &ScalarField,
    velocity: &VectorField,
    fluid: &Fluid,
    patch_name: &str,
    reference_area: f64,
    reference_length: f64,
    reference_velocity: f64,
    moment_center: [f64; 3],
) -> ForceResult {
    let mut result = ForceResult::default();

    let patch = match mesh.find_patch(patch_name) {
        Some(p) => p,
        None => return result,
    };

    let dynamic_pressure = 0.5 * fluid.density * reference_velocity * reference_velocity;

    for &face_idx in &patch.face_indices {
        let face = &mesh.faces[face_idx];
        let owner_idx = face.owner;

        let face_area = face.area();
        let face_normal = face.unit_normal();
        let face_center = face.center;

        // Pressure force: F_p = -p · A · n (outward normal from fluid perspective)
        let p = pressure.values.get(owner_idx).copied().unwrap_or(0.0);
        let pf = [
            -p * face_area * face_normal[0],
            -p * face_area * face_normal[1],
            -p * face_area * face_normal[2],
        ];

        // Viscous force: approximate wall shear stress
        // τ_w ≈ μ · |U| / d, direction opposite to velocity
        let vel = [
            velocity.x.values.get(owner_idx).copied().unwrap_or(0.0),
            velocity.y.values.get(owner_idx).copied().unwrap_or(0.0),
            velocity.z.values.get(owner_idx).copied().unwrap_or(0.0),
        ];

        let cell_center = mesh.cells.get(owner_idx).map(|c| c.center).unwrap_or(face_center);

        let dx = face_center[0] - cell_center[0];
        let dy = face_center[1] - cell_center[1];
        let dz = face_center[2] - cell_center[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();

        let vf = if dist > f64::EPSILON {
            let vel_mag = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt();
            let shear_mag = fluid.dynamic_viscosity * vel_mag / dist;
            let vel_dir = if vel_mag > f64::EPSILON {
                [vel[0] / vel_mag, vel[1] / vel_mag, vel[2] / vel_mag]
            } else {
                [0.0; 3]
            };
            [
                -shear_mag * face_area * vel_dir[0],
                -shear_mag * face_area * vel_dir[1],
                -shear_mag * face_area * vel_dir[2],
            ]
        } else {
            [0.0; 3]
        };

        // Accumulate forces
        for i in 0..3 {
            result.pressure_force[i] += pf[i];
            result.viscous_force[i] += vf[i];
        }

        // Moment arm from moment center to face center
        let rx = face_center[0] - moment_center[0];
        let ry = face_center[1] - moment_center[1];
        let rz = face_center[2] - moment_center[2];

        // Pressure moment: M_p = r × F_p
        let pm = cross([rx, ry, rz], pf);
        // Viscous moment: M_v = r × F_v
        let vm = cross([rx, ry, rz], vf);

        for i in 0..3 {
            result.pressure_moment[i] += pm[i];
            result.viscous_moment[i] += vm[i];
        }
    }

    // Total force and moment
    for i in 0..3 {
        result.total_force[i] = result.pressure_force[i] + result.viscous_force[i];
        result.total_moment[i] = result.pressure_moment[i] + result.viscous_moment[i];
    }

    // Aerodynamic coefficients
    // Lift is the y-component of total force, drag is the x-component
    if dynamic_pressure * reference_area > f64::EPSILON {
        result.lift_coefficient = result.total_force[1] / (dynamic_pressure * reference_area);
        result.drag_coefficient = result.total_force[0] / (dynamic_pressure * reference_area);
        result.moment_coefficient = result.total_moment[2]
            / (dynamic_pressure * reference_area * reference_length);
    }

    result
}

/// Computes the cross product of two 3D vectors.
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{BoundaryPatch, BoundaryType, Cell, Face, Mesh, Node};

    /// Builds a simple mesh with one cell and one boundary face for force testing.
    fn build_simple_force_mesh() -> (Mesh, ScalarField, VectorField, Fluid) {
        // One cell at origin with one boundary face at x=0.5
        let nodes = vec![
            Node::new(0, [0.0, 0.0, 0.0]),
            Node::new(1, [0.5, 0.0, 0.0]),
        ];

        let face = Face::new(0, 0, None, [1.0, 0.0, 0.0], [0.5, 0.0, 0.0], vec![0, 1]);
        let cell = Cell::new(0, [0.0, 0.0, 0.0], 1.0, vec![0], vec![], vec![0, 1]);

        let patch = BoundaryPatch::new("wall".to_string(), vec![0], BoundaryType::Wall);
        let mesh = Mesh {
            nodes,
            faces: vec![face],
            cells: vec![cell],
            boundary_patches: vec![patch],
            dimension: 3,
        };

        let pressure = ScalarField::constant("p", 1, 1, 100.0);
        let velocity = VectorField::constant("U", 1, 1, 10.0, 0.0, 0.0);
        let fluid = Fluid::air();

        (mesh, pressure, velocity, fluid)
    }

    #[test]
    fn test_compute_forces_patch_not_found() {
        let (mesh, pressure, velocity, fluid) = build_simple_force_mesh();
        let result = compute_forces(
            &mesh,
            &pressure,
            &velocity,
            &fluid,
            "nonexistent",
            1.0,
            1.0,
            1.0,
            [0.0; 3],
        );
        assert_eq!(result.pressure_force, [0.0; 3]);
        assert_eq!(result.viscous_force, [0.0; 3]);
        assert_eq!(result.total_force, [0.0; 3]);
    }

    #[test]
    fn test_compute_forces_pressure() {
        let (mesh, pressure, velocity, fluid) = build_simple_force_mesh();
        let result = compute_forces(
            &mesh,
            &pressure,
            &velocity,
            &fluid,
            "wall",
            1.0,
            1.0,
            1.0,
            [0.0; 3],
        );

        // Pressure force: F_p = -p * A * n = -100 * 1.0 * [1,0,0] = [-100, 0, 0]
        assert!((result.pressure_force[0] - (-100.0)).abs() < 1e-10);
        assert!(result.pressure_force[1].abs() < 1e-10);
        assert!(result.pressure_force[2].abs() < 1e-10);
    }

    #[test]
    fn test_compute_forces_viscous() {
        let (mesh, pressure, velocity, fluid) = build_simple_force_mesh();
        let result = compute_forces(
            &mesh,
            &pressure,
            &velocity,
            &fluid,
            "wall",
            1.0,
            1.0,
            1.0,
            [0.0; 3],
        );

        // Viscous force: τ = μ * |U| / d = μ * 10.0 / 0.5 = 20μ
        // F_v = -τ * A * vel_dir = -20μ * 1.0 * [1,0,0] = [-20μ, 0, 0]
        let expected_shear = fluid.dynamic_viscosity * 10.0 / 0.5;
        assert!(
            (result.viscous_force[0] - (-expected_shear)).abs() < 1e-10,
            "viscous_force[0] = {}, expected = {}",
            result.viscous_force[0],
            -expected_shear
        );
        assert!(result.viscous_force[1].abs() < 1e-10);
        assert!(result.viscous_force[2].abs() < 1e-10);
    }

    #[test]
    fn test_compute_forces_total() {
        let (mesh, pressure, velocity, fluid) = build_simple_force_mesh();
        let result = compute_forces(
            &mesh,
            &pressure,
            &velocity,
            &fluid,
            "wall",
            1.0,
            1.0,
            1.0,
            [0.0; 3],
        );

        for i in 0..3 {
            let expected = result.pressure_force[i] + result.viscous_force[i];
            assert!((result.total_force[i] - expected).abs() < 1e-10);
        }
    }

    #[test]
    fn test_compute_forces_coefficients() {
        let (mesh, pressure, velocity, fluid) = build_simple_force_mesh();
        let ref_area = 2.0;
        let ref_length = 1.0;
        let ref_vel = 10.0;
        let result = compute_forces(
            &mesh,
            &pressure,
            &velocity,
            &fluid,
            "wall",
            ref_area,
            ref_length,
            ref_vel,
            [0.0; 3],
        );

        let dyn_press = 0.5 * fluid.density * ref_vel * ref_vel;
        let expected_cd = result.total_force[0] / (dyn_press * ref_area);
        let expected_cl = result.total_force[1] / (dyn_press * ref_area);

        assert!((result.drag_coefficient - expected_cd).abs() < 1e-10);
        assert!((result.lift_coefficient - expected_cl).abs() < 1e-10);
    }

    #[test]
    fn test_compute_forces_moment() {
        let (mesh, pressure, velocity, fluid) = build_simple_force_mesh();
        let moment_center = [1.0, 0.0, 0.0];
        let result = compute_forces(
            &mesh,
            &pressure,
            &velocity,
            &fluid,
            "wall",
            1.0,
            1.0,
            1.0,
            moment_center,
        );

        // Moment arm: r = face_center - moment_center = [0.5-1.0, 0, 0] = [-0.5, 0, 0]
        // Pressure moment: r × F_p = [-0.5, 0, 0] × [-100, 0, 0] = [0, 0, 0]
        // (parallel vectors have zero cross product)
        assert!(result.pressure_moment[0].abs() < 1e-10);
        assert!(result.pressure_moment[1].abs() < 1e-10);
        assert!(result.pressure_moment[2].abs() < 1e-10);
    }

    #[test]
    fn test_cross_product() {
        let a = [1.0, 0.0, 0.0];
        let b = [0.0, 1.0, 0.0];
        let c = cross(a, b);
        assert!((c[0] - 0.0).abs() < 1e-10);
        assert!((c[1] - 0.0).abs() < 1e-10);
        assert!((c[2] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_force_result_default() {
        let result = ForceResult::default();
        assert_eq!(result.pressure_force, [0.0; 3]);
        assert_eq!(result.viscous_force, [0.0; 3]);
        assert_eq!(result.total_force, [0.0; 3]);
        assert_eq!(result.pressure_moment, [0.0; 3]);
        assert_eq!(result.viscous_moment, [0.0; 3]);
        assert_eq!(result.total_moment, [0.0; 3]);
        assert_eq!(result.lift_coefficient, 0.0);
        assert_eq!(result.drag_coefficient, 0.0);
        assert_eq!(result.moment_coefficient, 0.0);
    }
}
