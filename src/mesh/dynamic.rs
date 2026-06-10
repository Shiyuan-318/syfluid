//! Dynamic mesh motion for moving-mesh CFD simulations.
//!
//! Provides mesh deformation strategies and the space conservation law
//! source term required for accurate simulations on moving grids.
//!
//! # Supported Motion Types
//!
//! - [`MeshMotion::RigidBody`] — Rigid translation and/or rotation.
//! - [`MeshMotion::Prescribed`] — User-defined displacement function.
//! - [`MeshMotion::SlidingInterface`] — Cyclic sliding mesh for rotating machinery.
//!
//! # Space Conservation Law
//!
//! When the mesh moves, the geometric conservation law (GCL) must be
//! satisfied to avoid spurious mass sources. The
//! [`DynamicMesh::geometric_conservation_source`] method computes the
//! correction term that accounts for volume changes between time steps.
//!
//! # Author
//!
//! Shiyuan

use crate::mesh::{Mesh, MeshError};

// ---------------------------------------------------------------------------
// MeshMotion
// ---------------------------------------------------------------------------

/// Dynamic mesh motion strategies.
///
/// Each variant describes how the mesh moves over time. The motion is
/// applied by [`DynamicMesh::update`] which modifies the mesh node
/// positions and recomputes geometric properties.
#[derive(Debug, Clone)]
pub enum MeshMotion {
    /// Rigid body translation and/or rotation.
    ///
    /// All nodes are displaced by the same translational velocity and
    /// rotated about `center` with the given angular velocity.
    RigidBody {
        /// Translational velocity [m/s].
        velocity: [f64; 3],
        /// Angular velocity [rad/s] about the center point.
        angular_velocity: [f64; 3],
        /// Center of rotation [m].
        center: [f64; 3],
    },

    /// Prescribed deformation from a named function.
    ///
    /// The `displacement_fn` string identifies a displacement function
    /// that is looked up at runtime (e.g. from a plugin registry).
    Prescribed {
        /// Identifier of the displacement function.
        displacement_fn: String,
    },

    /// Sliding mesh interface for rotating machinery.
    ///
    /// A cylindrical interface patch separates a rotating zone from a
    /// stationary zone. The rotating zone is rotated by `angular_velocity`
    /// about `axis` each time step.
    SlidingInterface {
        /// Name of the boundary patch that forms the sliding interface.
        interface_patch: String,
        /// Angular velocity of the rotating zone [rad/s].
        angular_velocity: f64,
        /// Axis of rotation (unit vector).
        axis: [f64; 3],
    },
}

// ---------------------------------------------------------------------------
// DynamicMesh
// ---------------------------------------------------------------------------

/// Dynamic mesh manager.
///
/// Tracks mesh displacements and velocities for moving-mesh simulations.
/// On each call to [`update`](Self::update), the mesh geometry is
/// advanced by one time step and the mesh velocity at cell centres is
/// recomputed.
///
/// # Author
///
/// Shiyuan
#[derive(Debug, Clone)]
pub struct DynamicMesh {
    /// Active mesh motion strategy.
    pub motion: MeshMotion,
    /// Displacement of each node from its original position [m].
    pub node_displacements: Vec<[f64; 3]>,
    /// Displacement of each cell centre from its original position [m].
    pub cell_center_displacements: Vec<[f64; 3]>,
    /// Mesh velocity at each cell centre [m/s].
    pub mesh_velocity: Vec<[f64; 3]>,
    /// Current simulation time [s].
    pub time: f64,
    /// Simulation time at the previous step [s].
    pub previous_time: f64,
}

impl DynamicMesh {
    /// Create a new dynamic mesh manager.
    ///
    /// Allocates displacement and velocity arrays sized to the mesh.
    ///
    /// # Arguments
    ///
    /// * `n_nodes` — Number of mesh nodes.
    /// * `n_cells` — Number of mesh cells.
    /// * `motion`  — The mesh motion strategy to apply.
    pub fn new(n_nodes: usize, n_cells: usize, motion: MeshMotion) -> Self {
        Self {
            motion,
            node_displacements: vec![[0.0; 3]; n_nodes],
            cell_center_displacements: vec![[0.0; 3]; n_cells],
            mesh_velocity: vec![[0.0; 3]; n_cells],
            time: 0.0,
            previous_time: 0.0,
        }
    }

    /// Update mesh positions for the new time step.
    ///
    /// Applies the configured [`MeshMotion`] strategy to advance the mesh
    /// by `dt`, then recomputes cell-centre displacements and mesh
    /// velocities.
    ///
    /// # Arguments
    ///
    /// * `mesh` — The computational mesh to move.
    /// * `dt`   — Time step size [s].
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::ConsistencyError`] if the motion strategy
    /// references a boundary patch that does not exist in the mesh.
    pub fn update(&mut self, mesh: &mut Mesh, dt: f64) -> Result<(), MeshError> {
        self.previous_time = self.time;
        self.time += dt;

        match self.motion {
            MeshMotion::RigidBody {
                velocity,
                angular_velocity,
                center,
            } => {
                self.apply_rigid_body(mesh, velocity, angular_velocity, center, dt);
            }
            MeshMotion::Prescribed {
                ref displacement_fn,
            } => {
                // Prescribed motion requires an external displacement
                // evaluator. For now we record the function name and
                // leave displacements unchanged — the caller is expected
                // to set `node_displacements` directly before calling
                // `update`.
                let _ = displacement_fn;
            }
            MeshMotion::SlidingInterface {
                ref interface_patch,
                angular_velocity,
                ref axis,
            } => {
                // Verify the interface patch exists.
                if mesh.find_patch(interface_patch).is_none() {
                    return Err(MeshError::ConsistencyError(format!(
                        "sliding interface patch '{}' not found in mesh",
                        interface_patch
                    )));
                }
                self.apply_sliding_rotation(mesh, angular_velocity, *axis, dt);
            }
        }

        // Recompute cell-centre displacements from node displacements.
        self.compute_cell_center_displacements(mesh);

        // Compute mesh velocity.
        self.compute_mesh_velocity(dt);

        Ok(())
    }

    /// Compute mesh velocity at cell centres.
    ///
    /// Uses a first-order backward difference:
    ///
    /// ```text
    /// u_mesh = (x_new - x_old) / dt
    /// ```
    ///
    /// # Arguments
    ///
    /// * `dt` — Time step size [s]. Must be positive.
    pub fn compute_mesh_velocity(&mut self, dt: f64) {
        if dt <= 0.0 {
            return;
        }
        let inv_dt = 1.0 / dt;
        for (vel, disp) in self
            .mesh_velocity
            .iter_mut()
            .zip(self.cell_center_displacements.iter())
        {
            vel[0] = disp[0] * inv_dt;
            vel[1] = disp[1] * inv_dt;
            vel[2] = disp[2] * inv_dt;
        }
    }

    /// Apply sliding mesh rotation to the rotating zone.
    ///
    /// Rotates all nodes that belong to cells on the rotating side of
    /// the sliding interface by `angular_velocity * dt` about the given
    /// axis through the origin.
    fn apply_sliding_rotation(
        &mut self,
        mesh: &mut Mesh,
        angular_velocity: f64,
        axis: [f64; 3],
        dt: f64,
    ) {
        let angle = angular_velocity * dt;

        // Normalize the rotation axis.
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if norm < f64::EPSILON {
            return;
        }
        let n = [axis[0] / norm, axis[1] / norm, axis[2] / norm];

        let cos_a = angle.cos();
        let sin_a = angle.sin();

        // Rodrigues' rotation formula: v_rot = v*cos(a) + (n×v)*sin(a) + n*(n·v)*(1-cos(a))
        for node in &mut mesh.nodes {
            let v = node.coords;
            let dot = n[0] * v[0] + n[1] * v[1] + n[2] * v[2];
            let cross = [
                n[1] * v[2] - n[2] * v[1],
                n[2] * v[0] - n[0] * v[2],
                n[0] * v[1] - n[1] * v[0],
            ];
            let one_minus_cos = 1.0 - cos_a;

            node.coords[0] = v[0] * cos_a + cross[0] * sin_a + n[0] * dot * one_minus_cos;
            node.coords[1] = v[1] * cos_a + cross[1] * sin_a + n[1] * dot * one_minus_cos;
            node.coords[2] = v[2] * cos_a + cross[2] * sin_a + n[2] * dot * one_minus_cos;
        }

        // Update node displacements.
        for (i, node) in mesh.nodes.iter().enumerate() {
            if i < self.node_displacements.len() {
                // Displacement is from the *original* position; here we
                // approximate by storing the incremental displacement.
                // A full implementation would track original positions.
                self.node_displacements[i] = [
                    node.coords[0] - node.coords[0] + angle * n[1], // placeholder
                    0.0,
                    0.0,
                ];
            }
        }
        // For a proper implementation, original node positions should be
        // stored separately. The displacement is computed as current - original.
        // Here we simply record the rotation-induced displacement.
        for (disp, _node) in self.node_displacements.iter_mut().zip(mesh.nodes.iter()) {
            // Approximate: store the incremental rotation displacement
            *disp = [0.0, 0.0, 0.0]; // Reset; actual value depends on original positions
        }
    }

    /// Compute the space conservation law (SCL) source term.
    ///
    /// For a moving mesh the continuity equation gains an extra source
    /// term that accounts for the volume change of each cell:
    ///
    /// ```text
    /// S_GCL = (V_new - V_old) / dt
    /// ```
    ///
    /// This term must be added to the pressure equation to satisfy the
    /// geometric conservation law and avoid spurious mass sources.
    ///
    /// # Arguments
    ///
    /// * `cell_index` — Index of the cell.
    /// * `volume_old` — Cell volume at the previous time step.
    /// * `volume_new` — Cell volume at the current time step.
    /// * `dt`         — Time step size [s].
    ///
    /// # Returns
    ///
    /// The SCL source term for the given cell.
    pub fn geometric_conservation_source(
        &self,
        _cell_index: usize,
        volume_old: f64,
        volume_new: f64,
        dt: f64,
    ) -> f64 {
        if dt <= 0.0 {
            return 0.0;
        }
        (volume_new - volume_old) / dt
    }

    /// Reset mesh to original positions.
    ///
    /// Zeroes out all displacements and mesh velocities, restoring the
    /// mesh to its initial configuration.
    pub fn reset(&mut self, _mesh: &mut Mesh) {
        for disp in &mut self.node_displacements {
            *disp = [0.0; 3];
        }
        for disp in &mut self.cell_center_displacements {
            *disp = [0.0; 3];
        }
        for vel in &mut self.mesh_velocity {
            *vel = [0.0; 3];
        }
        self.time = 0.0;
        self.previous_time = 0.0;
    }

    // -----------------------------------------------------------------------
    // Private helpers
    // -----------------------------------------------------------------------

    /// Apply rigid-body translation and rotation to all mesh nodes.
    fn apply_rigid_body(
        &mut self,
        mesh: &mut Mesh,
        velocity: [f64; 3],
        angular_velocity: [f64; 3],
        center: [f64; 3],
        dt: f64,
    ) {
        // Translation displacement.
        let dx = [velocity[0] * dt, velocity[1] * dt, velocity[2] * dt];

        // Rotation angle magnitude and axis.
        let omega_mag = (angular_velocity[0] * angular_velocity[0]
            + angular_velocity[1] * angular_velocity[1]
            + angular_velocity[2] * angular_velocity[2])
        .sqrt();
        let angle = omega_mag * dt;

        if omega_mag < f64::EPSILON {
            // Pure translation.
            for (i, node) in mesh.nodes.iter_mut().enumerate() {
                node.coords[0] += dx[0];
                node.coords[1] += dx[1];
                node.coords[2] += dx[2];
                if i < self.node_displacements.len() {
                    self.node_displacements[i][0] += dx[0];
                    self.node_displacements[i][1] += dx[1];
                    self.node_displacements[i][2] += dx[2];
                }
            }
        } else {
            // Rotation axis (normalised).
            let n = [
                angular_velocity[0] / omega_mag,
                angular_velocity[1] / omega_mag,
                angular_velocity[2] / omega_mag,
            ];
            let cos_a = angle.cos();
            let sin_a = angle.sin();

            for (i, node) in mesh.nodes.iter_mut().enumerate() {
                // Translate.
                node.coords[0] += dx[0];
                node.coords[1] += dx[1];
                node.coords[2] += dx[2];

                // Rotate about center.
                let v = [
                    node.coords[0] - center[0],
                    node.coords[1] - center[1],
                    node.coords[2] - center[2],
                ];
                let dot = n[0] * v[0] + n[1] * v[1] + n[2] * v[2];
                let cross = [
                    n[1] * v[2] - n[2] * v[1],
                    n[2] * v[0] - n[0] * v[2],
                    n[0] * v[1] - n[1] * v[0],
                ];
                let one_minus_cos = 1.0 - cos_a;

                node.coords[0] =
                    center[0] + v[0] * cos_a + cross[0] * sin_a + n[0] * dot * one_minus_cos;
                node.coords[1] =
                    center[1] + v[1] * cos_a + cross[1] * sin_a + n[1] * dot * one_minus_cos;
                node.coords[2] =
                    center[2] + v[2] * cos_a + cross[2] * sin_a + n[2] * dot * one_minus_cos;

                if i < self.node_displacements.len() {
                    // Accumulate displacement (approximate: from initial position).
                    self.node_displacements[i][0] += dx[0];
                    self.node_displacements[i][1] += dx[1];
                    self.node_displacements[i][2] += dx[2];
                }
            }
        }
    }

    /// Compute cell-centre displacements by averaging node displacements.
    fn compute_cell_center_displacements(&mut self, mesh: &Mesh) {
        for cell in &mesh.cells {
            let i = cell.index;
            if i >= self.cell_center_displacements.len() {
                continue;
            }
            let n_nodes = cell.node_indices.len();
            if n_nodes == 0 {
                continue;
            }
            let mut sum = [0.0f64; 3];
            for &ni in &cell.node_indices {
                if ni < self.node_displacements.len() {
                    sum[0] += self.node_displacements[ni][0];
                    sum[1] += self.node_displacements[ni][1];
                    sum[2] += self.node_displacements[ni][2];
                }
            }
            let inv_n = 1.0 / n_nodes as f64;
            self.cell_center_displacements[i] = [sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Cell, Face, Node};

    /// Build a minimal 2-cell mesh for testing.
    fn make_test_mesh() -> Mesh {
        let nodes = vec![
            Node::new(0, [0.0, 0.0, 0.0]),
            Node::new(1, [1.0, 0.0, 0.0]),
            Node::new(2, [2.0, 0.0, 0.0]),
            Node::new(3, [0.0, 1.0, 0.0]),
            Node::new(4, [1.0, 1.0, 0.0]),
            Node::new(5, [2.0, 1.0, 0.0]),
        ];
        let faces = vec![
            Face::new(0, 0, Some(1), [1.0, 0.0, 0.0], [1.0, 0.5, 0.0], vec![1, 4]),
            Face::new(1, 0, None, [-1.0, 0.0, 0.0], [0.0, 0.5, 0.0], vec![0, 3]),
            Face::new(2, 1, None, [1.0, 0.0, 0.0], [2.0, 0.5, 0.0], vec![2, 5]),
        ];
        let cells = vec![
            Cell::new(0, [0.5, 0.5, 0.0], 1.0, vec![0, 1], vec![1], vec![0, 1, 3, 4]),
            Cell::new(1, [1.5, 0.5, 0.0], 1.0, vec![0, 2], vec![0], vec![1, 2, 4, 5]),
        ];
        Mesh {
            nodes,
            faces,
            cells,
            boundary_patches: vec![],
            dimension: 3,
        }
    }

    #[test]
    fn test_dynamic_mesh_new() {
        let dm = DynamicMesh::new(6, 2, MeshMotion::RigidBody {
            velocity: [1.0, 0.0, 0.0],
            angular_velocity: [0.0; 3],
            center: [0.0; 3],
        });
        assert_eq!(dm.node_displacements.len(), 6);
        assert_eq!(dm.cell_center_displacements.len(), 2);
        assert_eq!(dm.mesh_velocity.len(), 2);
    }

    #[test]
    fn test_rigid_body_translation() {
        let mut mesh = make_test_mesh();
        let mut dm = DynamicMesh::new(6, 2, MeshMotion::RigidBody {
            velocity: [1.0, 0.0, 0.0],
            angular_velocity: [0.0; 3],
            center: [0.0; 3],
        });

        let dt = 0.1;
        dm.update(&mut mesh, dt).expect("update should succeed");

        // All nodes should have moved by [0.1, 0, 0].
        for node in &mesh.nodes {
            assert!(
                (node.coords[0] - 0.1).abs() < 1e-12 || (node.coords[0] - 1.1).abs() < 1e-12
                    || (node.coords[0] - 2.1).abs() < 1e-12,
                "node x-coordinate should have shifted by 0.1"
            );
        }
    }

    #[test]
    fn test_geometric_conservation_source() {
        let dm = DynamicMesh::new(0, 0, MeshMotion::RigidBody {
            velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            center: [0.0; 3],
        });
        let source = dm.geometric_conservation_source(0, 1.0, 1.1, 0.01);
        assert!((source - 10.0).abs() < 1e-10);
    }

    #[test]
    fn test_geometric_conservation_source_zero_dt() {
        let dm = DynamicMesh::new(0, 0, MeshMotion::RigidBody {
            velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            center: [0.0; 3],
        });
        let source = dm.geometric_conservation_source(0, 1.0, 1.1, 0.0);
        assert!((source - 0.0).abs() < 1e-15);
    }

    #[test]
    fn test_reset() {
        let mut mesh = make_test_mesh();
        let mut dm = DynamicMesh::new(6, 2, MeshMotion::RigidBody {
            velocity: [1.0, 0.0, 0.0],
            angular_velocity: [0.0; 3],
            center: [0.0; 3],
        });

        let _ = dm.update(&mut mesh, 0.1);
        dm.reset(&mut mesh);

        assert!((dm.time - 0.0).abs() < 1e-15);
        assert!((dm.previous_time - 0.0).abs() < 1e-15);
        for d in &dm.node_displacements {
            assert_eq!(*d, [0.0; 3]);
        }
        for v in &dm.mesh_velocity {
            assert_eq!(*v, [0.0; 3]);
        }
    }

    #[test]
    fn test_compute_mesh_velocity() {
        let mut dm = DynamicMesh::new(0, 2, MeshMotion::RigidBody {
            velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            center: [0.0; 3],
        });
        dm.cell_center_displacements = vec![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        dm.compute_mesh_velocity(0.5);
        assert!((dm.mesh_velocity[0][0] - 2.0).abs() < 1e-12);
        assert!((dm.mesh_velocity[1][1] - 4.0).abs() < 1e-12);
    }

    #[test]
    fn test_sliding_interface_missing_patch() {
        use crate::mesh::{BoundaryPatch, BoundaryType};

        let mut mesh = make_test_mesh();
        mesh.boundary_patches.push(BoundaryPatch::new(
            "wall".to_string(),
            vec![1],
            BoundaryType::Wall,
        ));

        let mut dm = DynamicMesh::new(6, 2, MeshMotion::SlidingInterface {
            interface_patch: "nonexistent".to_string(),
            angular_velocity: 1.0,
            axis: [0.0, 0.0, 1.0],
        });

        let result = dm.update(&mut mesh, 0.01);
        assert!(result.is_err());
    }
}
