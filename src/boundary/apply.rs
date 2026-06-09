//! Boundary condition application routines.
//!
//! This module implements the methods on [`BoundaryManager`] that enforce
//! boundary conditions on scalar/vector fields and on the linear systems
//! that arise from FVM discretization.
//!
//! # Strategy
//!
//! - **Dirichlet BCs** (velocity inlet, wall for momentum, pressure outlet
//!   for pressure): the matrix diagonal is set to 1, the RHS to the BC
//!   value, and all off-diagonal entries in that row are zeroed.
//!
//! - **Neumann BCs** (symmetry, outflow, pressure outlet for velocity,
//!   velocity inlet for pressure): the diagonal and source terms are
//!   modified to enforce a zero-gradient condition at the boundary face.
//!
//! - **Pressure correction**: velocity inlet gets zero gradient (p' free),
//!   pressure outlet gets fixed value (p' = 0).
//!
//! - **Wall**: no-slip means velocity equals the wall velocity at the face.
//!
//! # Author
//!
//! Shiyuan

use crate::boundary::condition::{
    BoundaryCondition, BoundaryManager, EmptyBC, FarFieldBC, OutflowBC,
    PressureOutletBC, SymmetryBC, VelocityInletBC, WallBC,
};
use crate::discretization::{LinearSystem, ScalarField, SparseMatrix, VectorField};
use crate::mesh::{BoundaryType, Mesh};

// ---------------------------------------------------------------------------
// EquationType
// ---------------------------------------------------------------------------

/// Identifies the transport equation being solved.
///
/// The boundary condition treatment depends on which equation is being
/// assembled. For example, a velocity inlet is Dirichlet for momentum
/// but Neumann (zero gradient) for pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EquationType {
    /// X-momentum equation.
    MomentumX,
    /// Y-momentum equation.
    MomentumY,
    /// Z-momentum equation.
    MomentumZ,
    /// Pressure equation.
    Pressure,
    /// Pressure-correction (Poisson) equation.
    PressureCorrection,
    /// Generic scalar transport equation.
    Scalar,
}

impl EquationType {
    /// Returns the velocity component index (0, 1, or 2) if this is a
    /// momentum equation.
    pub fn velocity_component(self) -> Option<usize> {
        match self {
            EquationType::MomentumX => Some(0),
            EquationType::MomentumY => Some(1),
            EquationType::MomentumZ => Some(2),
            _ => None,
        }
    }

    /// Returns `true` if this is a momentum equation.
    pub fn is_momentum(self) -> bool {
        matches!(
            self,
            EquationType::MomentumX | EquationType::MomentumY | EquationType::MomentumZ
        )
    }

    /// Returns `true` if this is a pressure or pressure-correction equation.
    pub fn is_pressure(self) -> bool {
        matches!(
            self,
            EquationType::Pressure | EquationType::PressureCorrection
        )
    }
}

// ---------------------------------------------------------------------------
// BoundaryManager — application methods
// ---------------------------------------------------------------------------

impl BoundaryManager {
    /// Creates a [`BoundaryManager`] from mesh boundary patches with
    /// default conditions.
    ///
    /// Each boundary patch in the mesh is assigned a default boundary
    /// condition based on its [`BoundaryType`]:
    ///
    /// | `BoundaryType`        | Default `BoundaryCondition`                                    |
    /// |-----------------------|----------------------------------------------------------------|
    /// | `VelocityInlet`       | Zero velocity, 5% turbulence intensity, 0.01 m length scale    |
    /// | `PressureOutlet`      | Zero gauge pressure, backflow suppression off                   |
    /// | `Wall`                | No-slip, zero wall velocity, zero roughness                     |
    /// | `Symmetry`            | Symmetry (zero normal gradient + zero normal velocity)          |
    /// | `Periodic`            | Symmetry (placeholder — periodic handled at solver level)       |
    /// | `Outflow`             | Zero-gradient outflow                                          |
    /// | `FarField`            | Mach 0.0, 101325 Pa, 300 K, flow in +x direction              |
    /// | `Empty`               | Empty (2D front/back)                                          |
    pub fn from_mesh(mesh: &Mesh) -> Self {
        let mut conditions = Vec::with_capacity(mesh.boundary_patches.len());

        for patch in &mesh.boundary_patches {
            let condition = match patch.bc_type {
                BoundaryType::VelocityInlet => BoundaryCondition::VelocityInlet(VelocityInletBC {
                    velocity: [0.0; 3],
                    turbulence_intensity: 0.05,
                    turbulence_length_scale: 0.01,
                }),
                BoundaryType::PressureOutlet => {
                    BoundaryCondition::PressureOutlet(PressureOutletBC {
                        gauge_pressure: 0.0,
                        backflow_suppression: false,
                    })
                }
                BoundaryType::Wall => BoundaryCondition::Wall(WallBC {
                    velocity: [0.0; 3],
                    is_no_slip: true,
                    roughness_height: 0.0,
                }),
                BoundaryType::Symmetry => BoundaryCondition::Symmetry(SymmetryBC),
                BoundaryType::Periodic => BoundaryCondition::Symmetry(SymmetryBC),
                BoundaryType::Outflow => BoundaryCondition::Outflow(OutflowBC),
                BoundaryType::FarField => BoundaryCondition::FarField(FarFieldBC {
                    mach: 0.0,
                    pressure: 101325.0,
                    temperature: 300.0,
                    velocity_direction: [1.0, 0.0, 0.0],
                }),
                BoundaryType::Empty => BoundaryCondition::Empty(EmptyBC),
            };

            conditions.push(crate::boundary::condition::PatchBC {
                patch_name: patch.name.clone(),
                condition,
            });
        }

        Self { conditions }
    }

    /// Applies boundary conditions to a velocity field.
    ///
    /// For each boundary face, the velocity at that face is set according
    /// to the patch's boundary condition:
    ///
    /// - **VelocityInlet**: face velocity = prescribed inlet velocity.
    /// - **Wall**: face velocity = wall velocity (no-slip).
    /// - **Symmetry**: normal velocity component set to zero; tangential
    ///   components copied from the owner cell.
    /// - **Outflow**: face velocity = owner cell velocity (zero gradient).
    /// - **PressureOutlet**: face velocity = owner cell velocity (zero
    ///   gradient), unless backflow suppression is off.
    /// - **FarField**: face velocity = free-stream velocity.
    /// - **Empty**: face velocity = owner cell velocity.
    pub fn apply_velocity_bc(&self, velocity: &mut VectorField, mesh: &Mesh) {
        for patch in &mesh.boundary_patches {
            let condition = match self.get_condition(&patch.name) {
                Some(c) => c,
                None => continue,
            };

            for &face_idx in &patch.face_indices {
                let face = &mesh.faces[face_idx];
                let owner = face.owner;

                let face_vel = match condition {
                    BoundaryCondition::VelocityInlet(bc) => bc.velocity,
                    BoundaryCondition::Wall(bc) => {
                        if bc.is_no_slip {
                            bc.velocity
                        } else {
                            // Slip wall: copy tangential, zero normal
                            let cell_vel = [
                                velocity.x.values[owner],
                                velocity.y.values[owner],
                                velocity.z.values[owner],
                            ];
                            zero_normal_component(cell_vel, face.area_vector)
                        }
                    }
                    BoundaryCondition::Symmetry(_) => {
                        let cell_vel = [
                            velocity.x.values[owner],
                            velocity.y.values[owner],
                            velocity.z.values[owner],
                        ];
                        zero_normal_component(cell_vel, face.area_vector)
                    }
                    BoundaryCondition::Outflow(_) => [
                        velocity.x.values[owner],
                        velocity.y.values[owner],
                        velocity.z.values[owner],
                    ],
                    BoundaryCondition::PressureOutlet(bc) => {
                        // Zero gradient for velocity at pressure outlet
                        let _ = bc.backflow_suppression;
                        [
                            velocity.x.values[owner],
                            velocity.y.values[owner],
                            velocity.z.values[owner],
                        ]
                    }
                    BoundaryCondition::FarField(bc) => {
                        // Compute free-stream velocity from Mach, temperature,
                        // and direction.  gamma = 1.4, R = 287 J/(kg·K).
                        let gamma = 1.4;
                        let r_gas = 287.0;
                        let a = (gamma * r_gas * bc.temperature).sqrt(); // speed of sound
                        let v_mag = bc.mach * a;
                        let dir_norm = {
                            let d = bc.velocity_direction;
                            let mag = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                            if mag > f64::EPSILON {
                                [d[0] / mag, d[1] / mag, d[2] / mag]
                            } else {
                                [1.0, 0.0, 0.0]
                            }
                        };
                        [v_mag * dir_norm[0], v_mag * dir_norm[1], v_mag * dir_norm[2]]
                    }
                    BoundaryCondition::Empty(_) => [
                        velocity.x.values[owner],
                        velocity.y.values[owner],
                        velocity.z.values[owner],
                    ],
                };

                velocity.x.boundary_values[face_idx] = face_vel[0];
                velocity.y.boundary_values[face_idx] = face_vel[1];
                velocity.z.boundary_values[face_idx] = face_vel[2];
            }
        }
    }

    /// Applies boundary conditions to a pressure field.
    ///
    /// - **PressureOutlet**: face pressure = gauge pressure.
    /// - **VelocityInlet**: face pressure = owner cell pressure (zero gradient).
    /// - **Wall**: face pressure = owner cell pressure (zero gradient).
    /// - **Symmetry**: face pressure = owner cell pressure (zero normal gradient).
    /// - **Outflow**: face pressure = owner cell pressure (zero gradient).
    /// - **FarField**: face pressure = free-stream static pressure.
    /// - **Empty**: face pressure = owner cell pressure.
    pub fn apply_pressure_bc(&self, pressure: &mut ScalarField, mesh: &Mesh) {
        for patch in &mesh.boundary_patches {
            let condition = match self.get_condition(&patch.name) {
                Some(c) => c,
                None => continue,
            };

            for &face_idx in &patch.face_indices {
                let face = &mesh.faces[face_idx];
                let owner = face.owner;

                let face_p = match condition {
                    BoundaryCondition::PressureOutlet(bc) => bc.gauge_pressure,
                    BoundaryCondition::VelocityInlet(_) => pressure.values[owner],
                    BoundaryCondition::Wall(_) => pressure.values[owner],
                    BoundaryCondition::Symmetry(_) => pressure.values[owner],
                    BoundaryCondition::Outflow(_) => pressure.values[owner],
                    BoundaryCondition::FarField(bc) => bc.pressure,
                    BoundaryCondition::Empty(_) => pressure.values[owner],
                };

                pressure.boundary_values[face_idx] = face_p;
            }
        }
    }

    /// Applies boundary conditions to a linear system by modifying matrix
    /// rows for cells adjacent to boundary faces.
    ///
    /// # Dirichlet treatment
    ///
    /// For cells where a Dirichlet BC is imposed (e.g. velocity at a wall
    /// or inlet), the matrix row is modified as follows:
    ///
    /// - The diagonal entry is set to 1.0.
    /// - All off-diagonal entries in that row are set to 0.0.
    /// - The RHS entry is set to the prescribed boundary value.
    ///
    /// # Neumann (zero-gradient) treatment
    ///
    /// For cells where a Neumann BC is imposed (e.g. symmetry, outflow),
    /// the boundary face contribution is absorbed into the diagonal and
    /// source:
    ///
    /// - The off-diagonal coefficient for the boundary face is added to
    ///   the diagonal.
    /// - The boundary face contribution `a_b * phi_b` (where `phi_b` is
    ///   extrapolated from the owner cell value) is added to the source.
    ///
    /// # Pressure correction specifics
    ///
    /// - **Velocity inlet**: zero gradient for p' (Neumann).
    /// - **Pressure outlet**: fixed value p' = 0 (Dirichlet).
    ///
    /// # Arguments
    ///
    /// * `system`         — The linear system to modify.
    /// * `field`          — The current field values (used for Neumann
    ///                      extrapolation).
    /// * `mesh`           — The computational mesh.
    /// * `equation_type`  — Which equation is being assembled.
    pub fn apply_to_system(
        &self,
        system: &mut LinearSystem,
        field: &ScalarField,
        mesh: &Mesh,
        equation_type: EquationType,
    ) {
        let n_cells = mesh.num_cells();
        if system.size() != n_cells {
            return;
        }

        // Ensure the matrix is finalized before we modify it
        if !system.matrix.is_finalized() {
            system.matrix.finalize();
        }

        for patch in &mesh.boundary_patches {
            let condition = match self.get_condition(&patch.name) {
                Some(c) => c,
                None => continue,
            };

            for &face_idx in &patch.face_indices {
                let face = &mesh.faces[face_idx];
                let owner = face.owner;

                let is_dirichlet = is_dirichlet_for(condition, equation_type);
                let is_neumann = is_neumann_for(condition, equation_type);

                if is_dirichlet {
                    let bc_value = dirichlet_value(condition, equation_type, field, owner);
                    apply_dirichlet_row(&mut system.matrix, &mut system.rhs, owner, bc_value);
                } else if is_neumann {
                    apply_neumann_row(
                        &mut system.matrix,
                        &mut system.rhs,
                        owner,
                        field.values[owner],
                    );
                }
                // FarField and other special conditions are handled
                // separately at the solver level — no row modification here.
            }
        }
    }

    /// Returns the boundary face value for a scalar field.
    ///
    /// The returned value depends on the boundary condition type:
    ///
    /// - **Dirichlet conditions**: returns the prescribed value.
    /// - **Neumann conditions**: returns the owner cell value (zero gradient).
    /// - **FarField**: returns the free-stream pressure (for pressure) or
    ///   the owner cell value for other scalars.
    /// - **Empty**: returns the owner cell value.
    pub fn boundary_face_value(
        &self,
        field: &ScalarField,
        face_index: usize,
        mesh: &Mesh,
    ) -> f64 {
        if face_index >= mesh.faces.len() {
            return 0.0;
        }

        let face = &mesh.faces[face_index];
        let owner = face.owner;

        // Find which patch this face belongs to
        let condition = self.find_condition_for_face(face_index, mesh);

        match condition {
            Some(BoundaryCondition::PressureOutlet(bc)) => bc.gauge_pressure,
            Some(BoundaryCondition::VelocityInlet(_)) => field.values[owner],
            Some(BoundaryCondition::Wall(_)) => field.values[owner],
            Some(BoundaryCondition::Symmetry(_)) => field.values[owner],
            Some(BoundaryCondition::Outflow(_)) => field.values[owner],
            Some(BoundaryCondition::FarField(bc)) => bc.pressure,
            Some(BoundaryCondition::Empty(_)) => field.values[owner],
            None => field.values[owner],
        }
    }

    /// Returns the boundary face value for a velocity field.
    ///
    /// The returned velocity depends on the boundary condition type:
    ///
    /// - **VelocityInlet**: prescribed inlet velocity.
    /// - **Wall (no-slip)**: wall velocity.
    /// - **Wall (slip)**: owner cell velocity with zero normal component.
    /// - **Symmetry**: owner cell velocity with zero normal component.
    /// - **Outflow**: owner cell velocity (zero gradient).
    /// - **PressureOutlet**: owner cell velocity (zero gradient).
    /// - **FarField**: free-stream velocity.
    /// - **Empty**: owner cell velocity.
    pub fn boundary_velocity_value(
        &self,
        velocity: &VectorField,
        face_index: usize,
        mesh: &Mesh,
    ) -> [f64; 3] {
        if face_index >= mesh.faces.len() {
            return [0.0; 3];
        }

        let face = &mesh.faces[face_index];
        let owner = face.owner;

        let condition = self.find_condition_for_face(face_index, mesh);

        match condition {
            Some(BoundaryCondition::VelocityInlet(bc)) => bc.velocity,
            Some(BoundaryCondition::Wall(bc)) => {
                if bc.is_no_slip {
                    bc.velocity
                } else {
                    let cell_vel = [
                        velocity.x.values[owner],
                        velocity.y.values[owner],
                        velocity.z.values[owner],
                    ];
                    zero_normal_component(cell_vel, face.area_vector)
                }
            }
            Some(BoundaryCondition::Symmetry(_)) => {
                let cell_vel = [
                    velocity.x.values[owner],
                    velocity.y.values[owner],
                    velocity.z.values[owner],
                ];
                zero_normal_component(cell_vel, face.area_vector)
            }
            Some(BoundaryCondition::Outflow(_)) => [
                velocity.x.values[owner],
                velocity.y.values[owner],
                velocity.z.values[owner],
            ],
            Some(BoundaryCondition::PressureOutlet(_)) => [
                velocity.x.values[owner],
                velocity.y.values[owner],
                velocity.z.values[owner],
            ],
            Some(BoundaryCondition::FarField(bc)) => {
                let gamma = 1.4;
                let r_gas = 287.0;
                let a = (gamma * r_gas * bc.temperature).sqrt();
                let v_mag = bc.mach * a;
                let dir_norm = {
                    let d = bc.velocity_direction;
                    let mag = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    if mag > f64::EPSILON {
                        [d[0] / mag, d[1] / mag, d[2] / mag]
                    } else {
                        [1.0, 0.0, 0.0]
                    }
                };
                [v_mag * dir_norm[0], v_mag * dir_norm[1], v_mag * dir_norm[2]]
            }
            Some(BoundaryCondition::Empty(_)) => [
                velocity.x.values[owner],
                velocity.y.values[owner],
                velocity.z.values[owner],
            ],
            None => [
                velocity.x.values[owner],
                velocity.y.values[owner],
                velocity.z.values[owner],
            ],
        }
    }

    // -----------------------------------------------------------------------
    // Private helpers
    // -----------------------------------------------------------------------

    /// Looks up the boundary condition for a face by finding which patch
    /// it belongs to.
    fn find_condition_for_face(&self, face_index: usize, mesh: &Mesh) -> Option<&BoundaryCondition> {
        for patch in &mesh.boundary_patches {
            if patch.face_indices.contains(&face_index) {
                return self.get_condition(&patch.name);
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Free helper functions
// ---------------------------------------------------------------------------

/// Determines whether a given boundary condition acts as Dirichlet
/// for the specified equation type.
fn is_dirichlet_for(condition: &BoundaryCondition, equation_type: EquationType) -> bool {
    match condition {
        BoundaryCondition::VelocityInlet(_) => equation_type.is_momentum(),
        BoundaryCondition::Wall(_) => equation_type.is_momentum(),
        BoundaryCondition::PressureOutlet(_) => equation_type.is_pressure(),
        BoundaryCondition::Empty(_) => true,
        BoundaryCondition::Symmetry(_) => false,
        BoundaryCondition::Outflow(_) => false,
        BoundaryCondition::FarField(_) => false,
    }
}

/// Determines whether a given boundary condition acts as Neumann
/// (zero gradient) for the specified equation type.
fn is_neumann_for(condition: &BoundaryCondition, equation_type: EquationType) -> bool {
    match condition {
        BoundaryCondition::Symmetry(_) => true,
        BoundaryCondition::Outflow(_) => true,
        BoundaryCondition::VelocityInlet(_) => {
            matches!(
                equation_type,
                EquationType::Pressure
                    | EquationType::PressureCorrection
                    | EquationType::Scalar
            )
        }
        BoundaryCondition::Wall(_) => {
            matches!(
                equation_type,
                EquationType::Pressure
                    | EquationType::PressureCorrection
                    | EquationType::Scalar
            )
        }
        BoundaryCondition::PressureOutlet(_) => {
            matches!(
                equation_type,
                EquationType::MomentumX
                    | EquationType::MomentumY
                    | EquationType::MomentumZ
                    | EquationType::Scalar
            )
        }
        BoundaryCondition::Empty(_) => false,
        BoundaryCondition::FarField(_) => false,
    }
}

/// Returns the Dirichlet value for a given condition and equation type.
///
/// For momentum equations, this returns the appropriate velocity
/// component. For pressure equations at a pressure outlet, this
/// returns the gauge pressure (or zero for pressure correction).
fn dirichlet_value(
    condition: &BoundaryCondition,
    equation_type: EquationType,
    field: &ScalarField,
    owner: usize,
) -> f64 {
    match condition {
        BoundaryCondition::VelocityInlet(bc) => {
            if let Some(comp) = equation_type.velocity_component() {
                bc.velocity[comp]
            } else {
                field.values[owner]
            }
        }
        BoundaryCondition::Wall(bc) => {
            if let Some(comp) = equation_type.velocity_component() {
                bc.velocity[comp]
            } else {
                field.values[owner]
            }
        }
        BoundaryCondition::PressureOutlet(bc) => match equation_type {
            EquationType::Pressure => bc.gauge_pressure,
            EquationType::PressureCorrection => 0.0,
            _ => field.values[owner],
        },
        BoundaryCondition::Empty(_) => field.values[owner],
        _ => field.values[owner],
    }
}

/// Removes the normal component of a velocity vector with respect to a
/// face area vector, leaving only the tangential component.
///
/// This is used for symmetry and slip-wall conditions.
fn zero_normal_component(velocity: [f64; 3], area_vector: [f64; 3]) -> [f64; 3] {
    let area_mag_sq = area_vector[0] * area_vector[0]
        + area_vector[1] * area_vector[1]
        + area_vector[2] * area_vector[2];
    if area_mag_sq < f64::EPSILON {
        return velocity;
    }

    // v_n = (v · S) / |S|²  * S
    let dot = velocity[0] * area_vector[0]
        + velocity[1] * area_vector[1]
        + velocity[2] * area_vector[2];
    let scale = dot / area_mag_sq;

    [
        velocity[0] - scale * area_vector[0],
        velocity[1] - scale * area_vector[1],
        velocity[2] - scale * area_vector[2],
    ]
}

/// Applies a Dirichlet condition to a single row of the linear system.
///
/// Sets the diagonal to 1.0, zeros out all off-diagonal entries, and
/// sets the RHS to `value`.
fn apply_dirichlet_row(
    matrix: &mut SparseMatrix,
    rhs: &mut [f64],
    row: usize,
    value: f64,
) {
    let start = matrix.row_ptr[row];
    let end = matrix.row_ptr[row + 1];

    for idx in start..end {
        if matrix.col_idx[idx] == row {
            matrix.values[idx] = 1.0;
        } else {
            matrix.values[idx] = 0.0;
        }
    }

    rhs[row] = value;
}

/// Applies a Neumann (zero-gradient) condition to a single row of the
/// linear system.
///
/// The boundary face coefficient `a_b` is absorbed into the diagonal
/// and the source term is adjusted to enforce `phi_boundary = phi_owner`.
fn apply_neumann_row(
    matrix: &mut SparseMatrix,
    rhs: &mut [f64],
    row: usize,
    owner_value: f64,
) {
    // For a zero-gradient BC, the boundary face contribution is:
    //   a_b * (phi_N - phi_P) ≈ 0  (since phi_N = phi_P)
    // This means the off-diagonal coefficient for the boundary is
    // added to the diagonal and the contribution a_b * phi_P is
    // added to the source.
    let start = matrix.row_ptr[row];
    let end = matrix.row_ptr[row + 1];

    let mut diag_value = 0.0;
    let mut off_diag_sum = 0.0;

    for idx in start..end {
        if matrix.col_idx[idx] == row {
            diag_value = matrix.values[idx];
        } else {
            off_diag_sum += matrix.values[idx];
        }
    }

    // For zero-gradient: the boundary contribution is already
    // accounted for by setting phi_b = phi_P, so we add the
    // boundary coefficient to the diagonal and source.
    let boundary_coeff = off_diag_sum.abs();
    let new_diag = diag_value + boundary_coeff;

    // Update the diagonal
    for idx in start..end {
        if matrix.col_idx[idx] == row {
            matrix.values[idx] = new_diag;
            break;
        }
    }

    // Add boundary contribution to source
    rhs[row] += boundary_coeff * owner_value;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{BoundaryPatch, BoundaryType, Cell, Face, Node};

    /// Helper: build a small 2-cell mesh with one internal face and one
    /// boundary face per patch.
    fn build_test_mesh() -> Mesh {
        Mesh {
            nodes: vec![
                Node::new(0, [0.0, 0.0, 0.0]),
                Node::new(1, [1.0, 0.0, 0.0]),
                Node::new(2, [2.0, 0.0, 0.0]),
                Node::new(3, [0.0, 1.0, 0.0]),
                Node::new(4, [1.0, 1.0, 0.0]),
                Node::new(5, [2.0, 1.0, 0.0]),
            ],
            faces: vec![
                // Face 0: internal, between cell 0 and cell 1
                Face::new(0, 0, Some(1), [1.0, 0.0, 0.0], [1.0, 0.5, 0.5], vec![1, 4]),
                // Face 1: boundary, left side (inlet)
                Face::new(1, 0, None, [-1.0, 0.0, 0.0], [0.0, 0.5, 0.5], vec![0, 3]),
                // Face 2: boundary, right side (outlet)
                Face::new(2, 1, None, [1.0, 0.0, 0.0], [2.0, 0.5, 0.5], vec![2, 5]),
                // Face 3: boundary, top (wall)
                Face::new(3, 0, None, [0.0, 1.0, 0.0], [0.5, 1.0, 0.5], vec![3, 4]),
            ],
            cells: vec![
                Cell::new(0, [0.5, 0.5, 0.5], 1.0, vec![0, 1, 3], vec![1], vec![0, 1, 3, 4]),
                Cell::new(1, [1.5, 0.5, 0.5], 1.0, vec![0, 2], vec![0], vec![1, 2, 4, 5]),
            ],
            boundary_patches: vec![
                BoundaryPatch::new("inlet".to_string(), vec![1], BoundaryType::VelocityInlet),
                BoundaryPatch::new(
                    "outlet".to_string(),
                    vec![2],
                    BoundaryType::PressureOutlet,
                ),
                BoundaryPatch::new("wall".to_string(), vec![3], BoundaryType::Wall),
            ],
            dimension: 3,
        }
    }

    #[test]
    fn test_from_mesh_default_conditions() {
        let mesh = build_test_mesh();
        let mgr = BoundaryManager::from_mesh(&mesh);

        assert_eq!(mgr.num_patches(), 3);

        let inlet = mgr.get_condition("inlet").expect("inlet should exist");
        assert!(matches!(inlet, BoundaryCondition::VelocityInlet(_)));

        let outlet = mgr.get_condition("outlet").expect("outlet should exist");
        assert!(matches!(outlet, BoundaryCondition::PressureOutlet(_)));

        let wall = mgr.get_condition("wall").expect("wall should exist");
        assert!(matches!(wall, BoundaryCondition::Wall(_)));
    }

    #[test]
    fn test_apply_velocity_bc_inlet() {
        let mesh = build_test_mesh();
        let mut mgr = BoundaryManager::from_mesh(&mesh);

        mgr.set_condition(
            "inlet",
            BoundaryCondition::VelocityInlet(VelocityInletBC {
                velocity: [2.0, 0.0, 0.0],
                turbulence_intensity: 0.05,
                turbulence_length_scale: 0.01,
            }),
        );

        let mut vel = VectorField::zeros("U", mesh.num_cells(), mesh.num_faces());
        vel.x.values[0] = 1.0;
        vel.x.values[1] = 1.5;

        mgr.apply_velocity_bc(&mut vel, &mesh);

        // Face 1 (inlet) should have velocity [2.0, 0.0, 0.0]
        assert!((vel.x.boundary_values[1] - 2.0).abs() < 1e-12);
        assert!((vel.y.boundary_values[1] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_apply_velocity_bc_wall_no_slip() {
        let mesh = build_test_mesh();
        let mgr = BoundaryManager::from_mesh(&mesh);

        let mut vel = VectorField::zeros("U", mesh.num_cells(), mesh.num_faces());
        vel.x.values[0] = 5.0;
        vel.y.values[0] = 3.0;

        let mgr_copy = mgr;
        mgr_copy.apply_velocity_bc(&mut vel, &mesh);

        // Face 3 (wall, no-slip) should have velocity [0, 0, 0]
        assert!((vel.x.boundary_values[3] - 0.0).abs() < 1e-12);
        assert!((vel.y.boundary_values[3] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_apply_velocity_bc_symmetry() {
        let mesh = build_test_mesh();
        let mut mgr = BoundaryManager::from_mesh(&mesh);

        mgr.set_condition("wall", BoundaryCondition::Symmetry(SymmetryBC));

        let mut vel = VectorField::zeros("U", mesh.num_cells(), mesh.num_faces());
        vel.x.values[0] = 1.0; // tangential to top face (normal = y)
        vel.y.values[0] = 2.0; // normal to top face

        mgr.apply_velocity_bc(&mut vel, &mesh);

        // Face 3 (symmetry, normal in y): normal component should be zero
        assert!((vel.x.boundary_values[3] - 1.0).abs() < 1e-12); // tangential preserved
        assert!((vel.y.boundary_values[3] - 0.0).abs() < 1e-12); // normal zeroed
    }

    #[test]
    fn test_apply_velocity_bc_outflow() {
        let mesh = build_test_mesh();
        let mut mgr = BoundaryManager::from_mesh(&mesh);

        mgr.set_condition("outlet", BoundaryCondition::Outflow(OutflowBC));

        let mut vel = VectorField::zeros("U", mesh.num_cells(), mesh.num_faces());
        vel.x.values[1] = 3.0;
        vel.y.values[1] = 1.0;

        mgr.apply_velocity_bc(&mut vel, &mesh);

        // Face 2 (outflow): zero gradient, so face vel = cell 1 vel
        assert!((vel.x.boundary_values[2] - 3.0).abs() < 1e-12);
        assert!((vel.y.boundary_values[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_apply_pressure_bc() {
        let mesh = build_test_mesh();
        let mut mgr = BoundaryManager::from_mesh(&mesh);

        mgr.set_condition(
            "outlet",
            BoundaryCondition::PressureOutlet(PressureOutletBC {
                gauge_pressure: 101325.0,
                backflow_suppression: false,
            }),
        );

        let mut pressure = ScalarField::constant("p", mesh.num_cells(), mesh.num_faces(), 0.0);
        pressure.values[0] = 5000.0;
        pressure.values[1] = 3000.0;

        mgr.apply_pressure_bc(&mut pressure, &mesh);

        // Face 2 (outlet): fixed pressure = 101325.0
        assert!((pressure.boundary_values[2] - 101325.0).abs() < 1e-12);

        // Face 1 (inlet): zero gradient, so face p = cell 0 p = 5000.0
        assert!((pressure.boundary_values[1] - 5000.0).abs() < 1e-12);

        // Face 3 (wall): zero gradient, so face p = cell 0 p = 5000.0
        assert!((pressure.boundary_values[3] - 5000.0).abs() < 1e-12);
    }

    #[test]
    fn test_apply_to_system_dirichlet() {
        let mesh = build_test_mesh();
        let mut mgr = BoundaryManager::from_mesh(&mesh);

        // Set inlet velocity x = 2.0
        mgr.set_condition(
            "inlet",
            BoundaryCondition::VelocityInlet(VelocityInletBC {
                velocity: [2.0, 0.0, 0.0],
                turbulence_intensity: 0.05,
                turbulence_length_scale: 0.01,
            }),
        );

        // Change wall and outlet to symmetry so they don't affect the
        // Dirichlet test for cell 0 (symmetry is Neumann for momentum,
        // which modifies diagonal/RHS but doesn't zero out off-diag)
        mgr.set_condition("wall", BoundaryCondition::Symmetry(SymmetryBC));
        mgr.set_condition("outlet", BoundaryCondition::Symmetry(SymmetryBC));

        let mut system = LinearSystem::new(2);
        system.matrix.add_entry(0, 0, 5.0);
        system.matrix.add_entry(0, 1, -1.0);
        system.matrix.add_entry(1, 0, -1.0);
        system.matrix.add_entry(1, 1, 5.0);
        system.rhs = vec![10.0, 20.0];
        system.matrix.finalize();

        let field = ScalarField::constant("Ux", 2, mesh.num_faces(), 1.0);

        mgr.apply_to_system(&mut system, &field, &mesh, EquationType::MomentumX);

        // Cell 0 is adjacent to the inlet face → Dirichlet row
        assert!((system.matrix.get(0, 0).expect("should exist") - 1.0).abs() < 1e-12);
        assert!((system.matrix.get(0, 1).expect("should exist") - 0.0).abs() < 1e-12);
        assert!((system.rhs[0] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_apply_to_system_pressure_outlet_dirichlet() {
        let mesh = build_test_mesh();
        let mut mgr = BoundaryManager::from_mesh(&mesh);

        mgr.set_condition(
            "outlet",
            BoundaryCondition::PressureOutlet(PressureOutletBC {
                gauge_pressure: 0.0,
                backflow_suppression: false,
            }),
        );

        let mut system = LinearSystem::new(2);
        system.matrix.add_entry(0, 0, 5.0);
        system.matrix.add_entry(0, 1, -1.0);
        system.matrix.add_entry(1, 0, -1.0);
        system.matrix.add_entry(1, 1, 5.0);
        system.rhs = vec![10.0, 20.0];
        system.matrix.finalize();

        let field = ScalarField::constant("p", 2, mesh.num_faces(), 0.0);

        mgr.apply_to_system(&mut system, &field, &mesh, EquationType::Pressure);

        // Cell 1 is adjacent to the outlet face → Dirichlet for pressure
        assert!((system.matrix.get(1, 1).expect("should exist") - 1.0).abs() < 1e-12);
        assert!((system.matrix.get(1, 0).expect("should exist") - 0.0).abs() < 1e-12);
        assert!((system.rhs[1] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_apply_to_system_pressure_correction() {
        let mesh = build_test_mesh();
        let mut mgr = BoundaryManager::from_mesh(&mesh);

        mgr.set_condition(
            "outlet",
            BoundaryCondition::PressureOutlet(PressureOutletBC {
                gauge_pressure: 5000.0,
                backflow_suppression: false,
            }),
        );

        let mut system = LinearSystem::new(2);
        system.matrix.add_entry(0, 0, 5.0);
        system.matrix.add_entry(0, 1, -1.0);
        system.matrix.add_entry(1, 0, -1.0);
        system.matrix.add_entry(1, 1, 5.0);
        system.rhs = vec![10.0, 20.0];
        system.matrix.finalize();

        let field = ScalarField::constant("pp", 2, mesh.num_faces(), 0.0);

        mgr.apply_to_system(
            &mut system,
            &field,
            &mesh,
            EquationType::PressureCorrection,
        );

        // Cell 1 is adjacent to outlet → Dirichlet p' = 0
        assert!((system.matrix.get(1, 1).expect("should exist") - 1.0).abs() < 1e-12);
        assert!((system.rhs[1] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_apply_to_system_neumann_symmetry() {
        let mesh = build_test_mesh();
        let mut mgr = BoundaryManager::from_mesh(&mesh);

        mgr.set_condition("wall", BoundaryCondition::Symmetry(SymmetryBC));

        let mut system = LinearSystem::new(2);
        system.matrix.add_entry(0, 0, 3.0);
        system.matrix.add_entry(0, 1, -1.0);
        system.matrix.add_entry(1, 0, -1.0);
        system.matrix.add_entry(1, 1, 3.0);
        system.rhs = vec![5.0, 10.0];
        system.matrix.finalize();

        let field = ScalarField::constant("p", 2, mesh.num_faces(), 100.0);

        mgr.apply_to_system(&mut system, &field, &mesh, EquationType::Pressure);

        // Cell 0 is adjacent to symmetry face → Neumann
        let new_diag = system.matrix.get(0, 0).expect("should exist");
        assert!(new_diag > 3.0, "diagonal should increase for Neumann BC");
        assert!(
            system.rhs[0] > 5.0,
            "RHS should increase for Neumann BC with positive field value"
        );
    }

    #[test]
    fn test_boundary_face_value_scalar() {
        let mesh = build_test_mesh();
        let mut mgr = BoundaryManager::from_mesh(&mesh);

        mgr.set_condition(
            "outlet",
            BoundaryCondition::PressureOutlet(PressureOutletBC {
                gauge_pressure: 101325.0,
                backflow_suppression: false,
            }),
        );

        let pressure = ScalarField::constant("p", 2, mesh.num_faces(), 5000.0);

        // Outlet face (face 2): should return gauge pressure
        let val = mgr.boundary_face_value(&pressure, 2, &mesh);
        assert!((val - 101325.0).abs() < 1e-12);

        // Inlet face (face 1): zero gradient → owner cell value
        let val = mgr.boundary_face_value(&pressure, 1, &mesh);
        assert!((val - 5000.0).abs() < 1e-12);
    }

    #[test]
    fn test_boundary_velocity_value() {
        let mesh = build_test_mesh();
        let mut mgr = BoundaryManager::from_mesh(&mesh);

        mgr.set_condition(
            "inlet",
            BoundaryCondition::VelocityInlet(VelocityInletBC {
                velocity: [3.0, 0.5, 0.0],
                turbulence_intensity: 0.05,
                turbulence_length_scale: 0.01,
            }),
        );

        let vel = VectorField::zeros("U", 2, mesh.num_faces());

        // Inlet face (face 1): should return prescribed velocity
        let v = mgr.boundary_velocity_value(&vel, 1, &mesh);
        assert!((v[0] - 3.0).abs() < 1e-12);
        assert!((v[1] - 0.5).abs() < 1e-12);
        assert!((v[2] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_boundary_face_value_out_of_range() {
        let mesh = build_test_mesh();
        let mgr = BoundaryManager::from_mesh(&mesh);
        let field = ScalarField::constant("p", 2, mesh.num_faces(), 1.0);

        let val = mgr.boundary_face_value(&field, 999, &mesh);
        assert!((val - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_boundary_velocity_value_out_of_range() {
        let mesh = build_test_mesh();
        let mgr = BoundaryManager::from_mesh(&mesh);
        let vel = VectorField::zeros("U", 2, mesh.num_faces());

        let v = mgr.boundary_velocity_value(&vel, 999, &mesh);
        assert_eq!(v, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_equation_type_helpers() {
        assert_eq!(EquationType::MomentumX.velocity_component(), Some(0));
        assert_eq!(EquationType::MomentumY.velocity_component(), Some(1));
        assert_eq!(EquationType::MomentumZ.velocity_component(), Some(2));
        assert_eq!(EquationType::Pressure.velocity_component(), None);

        assert!(EquationType::MomentumX.is_momentum());
        assert!(!EquationType::Pressure.is_momentum());

        assert!(EquationType::Pressure.is_pressure());
        assert!(EquationType::PressureCorrection.is_pressure());
        assert!(!EquationType::MomentumX.is_pressure());
    }

    #[test]
    fn test_zero_normal_component() {
        // Velocity [1, 2, 3], area vector [0, 1, 0] (normal in y)
        // Normal component: 2 in y → remove it
        let result = zero_normal_component([1.0, 2.0, 3.0], [0.0, 1.0, 0.0]);
        assert!((result[0] - 1.0).abs() < 1e-12);
        assert!((result[1] - 0.0).abs() < 1e-12);
        assert!((result[2] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_zero_normal_component_zero_area() {
        let result = zero_normal_component([1.0, 2.0, 3.0], [0.0; 3]);
        assert_eq!(result, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_apply_velocity_bc_moving_wall() {
        let mesh = build_test_mesh();
        let mut mgr = BoundaryManager::from_mesh(&mesh);

        mgr.set_condition(
            "wall",
            BoundaryCondition::Wall(WallBC {
                velocity: [1.0, 0.0, 0.0],
                is_no_slip: true,
                roughness_height: 0.0,
            }),
        );

        let mut vel = VectorField::zeros("U", mesh.num_cells(), mesh.num_faces());
        vel.x.values[0] = 5.0;

        mgr.apply_velocity_bc(&mut vel, &mesh);

        // Face 3 (moving wall): velocity should be wall velocity
        assert!((vel.x.boundary_values[3] - 1.0).abs() < 1e-12);
        assert!((vel.y.boundary_values[3] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_apply_velocity_bc_far_field() {
        let mesh = build_test_mesh();
        let mut mgr = BoundaryManager::from_mesh(&mesh);

        mgr.set_condition(
            "inlet",
            BoundaryCondition::FarField(FarFieldBC {
                mach: 0.5,
                pressure: 101325.0,
                temperature: 300.0,
                velocity_direction: [1.0, 0.0, 0.0],
            }),
        );

        let mut vel = VectorField::zeros("U", mesh.num_cells(), mesh.num_faces());

        mgr.apply_velocity_bc(&mut vel, &mesh);

        // v = M * a = 0.5 * sqrt(1.4 * 287 * 300) ≈ 0.5 * 347.2 ≈ 173.6
        let expected_vx = 0.5_f64 * (1.4_f64 * 287.0_f64 * 300.0_f64).sqrt();
        assert!((vel.x.boundary_values[1] - expected_vx).abs() < 1e-6);
        assert!((vel.y.boundary_values[1] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_apply_to_system_inlet_neumann_for_pressure() {
        let mesh = build_test_mesh();
        let mut mgr = BoundaryManager::from_mesh(&mesh);

        mgr.set_condition(
            "inlet",
            BoundaryCondition::VelocityInlet(VelocityInletBC {
                velocity: [2.0, 0.0, 0.0],
                turbulence_intensity: 0.05,
                turbulence_length_scale: 0.01,
            }),
        );

        let mut system = LinearSystem::new(2);
        system.matrix.add_entry(0, 0, 3.0);
        system.matrix.add_entry(0, 1, -1.0);
        system.matrix.add_entry(1, 0, -1.0);
        system.matrix.add_entry(1, 1, 3.0);
        system.rhs = vec![5.0, 10.0];
        system.matrix.finalize();

        let field = ScalarField::constant("p", 2, mesh.num_faces(), 100.0);

        // For pressure equation, velocity inlet is Neumann
        mgr.apply_to_system(&mut system, &field, &mesh, EquationType::Pressure);

        // Cell 0 is adjacent to inlet → Neumann for pressure
        let new_diag = system.matrix.get(0, 0).expect("should exist");
        assert!(new_diag > 3.0, "diagonal should increase for Neumann BC");
    }

    #[test]
    fn test_apply_to_system_wall_neumann_for_pressure() {
        let mesh = build_test_mesh();
        let mgr = BoundaryManager::from_mesh(&mesh);

        let mut system = LinearSystem::new(2);
        system.matrix.add_entry(0, 0, 3.0);
        system.matrix.add_entry(0, 1, -1.0);
        system.matrix.add_entry(1, 0, -1.0);
        system.matrix.add_entry(1, 1, 3.0);
        system.rhs = vec![5.0, 10.0];
        system.matrix.finalize();

        let field = ScalarField::constant("p", 2, mesh.num_faces(), 50.0);

        // Wall is Neumann for pressure
        mgr.apply_to_system(&mut system, &field, &mesh, EquationType::Pressure);

        // Cell 0 is adjacent to wall face → Neumann for pressure
        let new_diag = system.matrix.get(0, 0).expect("should exist");
        assert!(new_diag > 3.0, "diagonal should increase for Neumann BC");
    }

    #[test]
    fn test_apply_to_system_size_mismatch() {
        let mesh = build_test_mesh();
        let mgr = BoundaryManager::from_mesh(&mesh);

        // System size doesn't match mesh cells
        let mut system = LinearSystem::new(5);
        system.matrix.add_entry(0, 0, 1.0);
        system.matrix.finalize();

        let field = ScalarField::constant("p", 2, mesh.num_faces(), 1.0);

        // Should return early without panicking
        mgr.apply_to_system(&mut system, &field, &mesh, EquationType::Pressure);
    }
}
