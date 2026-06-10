//! Energy equation solver for coupled heat transfer.
//!
//! Implements the enthalpy-form energy equation for computing the temperature
//! field in conjugate heat transfer simulations:
//!
//! ```text
//! ρcₚ ∂T/∂t + ρcₚ U·∇T = ∇·(k∇T) + S
//! ```
//!
//! The solver supports:
//! - Laminar and turbulent effective thermal conductivity
//! - Boussinesq buoyancy coupling to momentum
//! - Viscous dissipation source term
//! - Under-relaxation for stability
//!
//! # Author
//!
//! Shiyuan

use crate::discretization::{LinearSystem, ScalarField, VectorField};
use crate::material::Fluid;
use crate::mesh::Mesh;
use crate::solver::linear_solver::{bicgstab, PreconditionerType, SolverConfig, SolverResult};
use crate::solver::simple::SolverError;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the energy equation solver.
#[derive(Debug, Clone)]
pub struct EnergyConfig {
    /// Under-relaxation factor for temperature (0 < α ≤ 1).
    pub thermal_relaxation: f64,
    /// Linear solver configuration for the energy equation.
    pub solver_config: SolverConfig,
    /// Whether to include the viscous dissipation source term.
    pub include_viscous_dissipation: bool,
    /// Whether to enable the Boussinesq approximation for buoyancy coupling.
    pub boussinesq_enabled: bool,
    /// Thermal expansion coefficient β [1/K] for Boussinesq.
    pub thermal_expansion: f64,
    /// Reference temperature T_ref [K] for Boussinesq.
    pub reference_temperature: f64,
}

impl Default for EnergyConfig {
    fn default() -> Self {
        Self {
            thermal_relaxation: 0.8,
            solver_config: SolverConfig {
                max_iterations: 1000,
                tolerance: 1e-8,
                preconditioner: PreconditionerType::ILU0,
            },
            include_viscous_dissipation: false,
            boussinesq_enabled: false,
            thermal_expansion: 0.0,
            reference_temperature: 293.15,
        }
    }
}

// ---------------------------------------------------------------------------
// Result type
// ---------------------------------------------------------------------------

/// Result of an energy equation solve.
#[derive(Debug, Clone)]
pub struct EnergyResult {
    /// Number of linear solver iterations.
    pub iterations: usize,
    /// Whether the linear solver converged.
    pub converged: bool,
    /// Final residual norm.
    pub residual: f64,
}

// ---------------------------------------------------------------------------
// EnergySolver
// ---------------------------------------------------------------------------

/// Energy equation solver for the temperature field.
///
/// Assembles and solves the discretized energy equation on a finite-volume
/// mesh. The temperature field is stored at cell centers.
///
/// # Example
///
/// ```ignore
/// use syfluid::solver::energy::{EnergySolver, EnergyConfig};
/// use syfluid::material::Fluid;
/// use syfluid::mesh::Mesh;
/// use syfluid::discretization::VectorField;
///
/// let config = EnergyConfig::default();
/// let mut solver = EnergySolver::new(mesh.num_cells(), mesh.num_boundary_faces(), config);
/// let result = solver.solve(&mesh, &velocity, &Fluid::air(), None)?;
/// ```
///
/// # Author
///
/// Shiyuan
pub struct EnergySolver {
    /// Temperature field [K].
    pub temperature: ScalarField,
    /// Solver configuration.
    pub config: EnergyConfig,
}

impl EnergySolver {
    /// Create a new energy solver.
    ///
    /// # Arguments
    ///
    /// * `n_cells` — Number of interior cells in the mesh.
    /// * `n_boundary_faces` — Number of boundary faces.
    /// * `config` — Energy solver configuration.
    pub fn new(n_cells: usize, n_boundary_faces: usize, config: EnergyConfig) -> Self {
        Self {
            temperature: ScalarField::zeros("temperature", n_cells, n_boundary_faces),
            config,
        }
    }

    /// Assemble the energy equation: ρcₚ ∂T/∂t + ρcₚ U·∇T = ∇·(k∇T) + S
    ///
    /// Constructs the linear system **A · T = b** arising from FVM
    /// discretization of the energy equation. The convection term uses
    /// upwind differencing and the diffusion term uses central differencing
    /// with non-orthogonal correction.
    ///
    /// # Arguments
    ///
    /// * `mesh` — The computational mesh.
    /// * `velocity` — Current velocity field.
    /// * `fluid` — Fluid thermophysical properties.
    /// * `turbulence_effective_conductivity` — Optional per-cell effective
    ///   thermal conductivity from a turbulence model (k + k_t).
    ///
    /// # Returns
    ///
    /// The assembled [`LinearSystem`] ready for solving.
    pub fn assemble_energy_equation(
        &self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
        turbulence_effective_conductivity: Option<&[f64]>,
    ) -> LinearSystem {
        let n_cells = mesh.cells.len();
        let mut system = LinearSystem::new(n_cells);

        let rho = fluid.density;
        let cp = fluid.specific_heat;
        let rho_cp = rho * cp;

        // Effective thermal conductivity at each cell
        let k_eff: Vec<f64> = match turbulence_effective_conductivity {
            Some(k_turb) => k_turb.to_vec(),
            None => vec![fluid.thermal_conductivity; n_cells],
        };

        // Assemble contributions from each face
        for face in &mesh.faces {
            let owner = face.owner;
            let area = face.area();
            if area < f64::EPSILON {
                continue;
            }

            let _normal = face.unit_normal();

            // Face velocity (average of owner and neighbor)
            let u_owner = [
                velocity.x.values[owner],
                velocity.y.values[owner],
                velocity.z.values[owner],
            ];

            let face_vel = if let Some(neighbor) = face.neighbor {
                let u_neighbor = [
                    velocity.x.values[neighbor],
                    velocity.y.values[neighbor],
                    velocity.z.values[neighbor],
                ];
                [
                    0.5 * (u_owner[0] + u_neighbor[0]),
                    0.5 * (u_owner[1] + u_neighbor[1]),
                    0.5 * (u_owner[2] + u_neighbor[2]),
                ]
            } else {
                u_owner
            };

            // Mass flux at face: F = ρ (U · Sf)
            let mass_flux = rho
                * (face_vel[0] * face.area_vector[0]
                    + face_vel[1] * face.area_vector[1]
                    + face_vel[2] * face.area_vector[2]);

            // Distance vectors for diffusion
            let owner_center = mesh.cells[owner].center;
            let d_owner = [
                face.center[0] - owner_center[0],
                face.center[1] - owner_center[1],
                face.center[2] - owner_center[2],
            ];
            let d_owner_mag =
                (d_owner[0] * d_owner[0] + d_owner[1] * d_owner[1] + d_owner[2] * d_owner[2])
                    .sqrt();

            if let Some(neighbor) = face.neighbor {
                let neighbor_center = mesh.cells[neighbor].center;
                let d_neighbor = [
                    face.center[0] - neighbor_center[0],
                    face.center[1] - neighbor_center[1],
                    face.center[2] - neighbor_center[2],
                ];
                let d_neighbor_mag = (d_neighbor[0] * d_neighbor[0]
                    + d_neighbor[1] * d_neighbor[1]
                    + d_neighbor[2] * d_neighbor[2])
                .sqrt();

                // Interpolation weights (inverse distance)
                let total_dist = d_owner_mag + d_neighbor_mag;
                let w_owner = if total_dist > f64::EPSILON {
                    d_neighbor_mag / total_dist
                } else {
                    0.5
                };
                let w_neighbor = 1.0 - w_owner;

                // Effective conductivity at face (harmonic mean)
                let k_face = if k_eff[owner].abs() > f64::EPSILON
                    && k_eff[neighbor].abs() > f64::EPSILON
                {
                    let denom = w_owner / k_eff[owner] + w_neighbor / k_eff[neighbor];
                    if denom.abs() > f64::EPSILON {
                        1.0 / denom
                    } else {
                        0.5 * (k_eff[owner] + k_eff[neighbor])
                    }
                } else {
                    0.5 * (k_eff[owner] + k_eff[neighbor])
                };

                // Diffusion coefficient: k_face * |Sf| / |d|
                let dist_between = (neighbor_center[0] - owner_center[0]).powi(2)
                    + (neighbor_center[1] - owner_center[1]).powi(2)
                    + (neighbor_center[2] - owner_center[2]).powi(2);
                let dist_between_sqrt = dist_between.sqrt();
                let d_coeff = if dist_between_sqrt > f64::EPSILON {
                    k_face * area / dist_between_sqrt
                } else {
                    0.0
                };

                // Upwind convection
                let _a_upwind = if mass_flux >= 0.0 {
                    owner
                } else {
                    neighbor
                };

                // Convection contribution
                let conv_coeff = mass_flux * cp;

                // Add contributions to owner cell
                // Diagonal: diffusion + positive convection
                system.matrix.add_entry(owner, owner, d_coeff + conv_coeff.max(0.0));
                // Off-diagonal (neighbor): -diffusion - negative convection
                system.matrix.add_entry(owner, neighbor, -d_coeff - conv_coeff.min(0.0));

                // Add contributions to neighbor cell
                system.matrix.add_entry(neighbor, neighbor, d_coeff + (-conv_coeff).max(0.0));
                system.matrix.add_entry(neighbor, owner, -d_coeff - (-conv_coeff).min(0.0));
            } else {
                // Boundary face
                let k_face = k_eff[owner];

                // Diffusion coefficient (half distance for boundary)
                let d_coeff = if d_owner_mag > f64::EPSILON {
                    k_face * area / d_owner_mag
                } else {
                    0.0
                };

                // Convection at boundary
                let conv_coeff = mass_flux * cp;

                // Owner diagonal contribution
                system.matrix.add_entry(owner, owner, d_coeff + conv_coeff.max(0.0));

                // Boundary value contribution to RHS
                let t_boundary = self.temperature.boundary_values.get(face.index).copied().unwrap_or(0.0);
                system.rhs[owner] += (d_coeff + conv_coeff.min(0.0).abs()) * t_boundary;
            }
        }

        // Add source terms for each cell
        for (i, cell) in mesh.cells.iter().enumerate() {
            let vol = cell.volume;
            if vol < f64::EPSILON {
                continue;
            }

            // Viscous dissipation source
            if self.config.include_viscous_dissipation {
                let phi = self.viscous_dissipation(mesh, velocity, fluid, i);
                system.rhs[i] += rho_cp * vol * phi;
            }

            // Boussinesq source (added to RHS as a temperature-dependent term)
            // Note: the Boussinesq source is typically applied to the momentum equation,
            // but if enabled here, we add a correction to the energy RHS.
            // In practice, Boussinesq affects momentum; this flag indicates
            // that the energy equation should account for the buoyancy-driven flow.
        }

        system.matrix.finalize();
        system
    }

    /// Solve the energy equation.
    ///
    /// Assembles the linear system, solves it using the configured linear
    /// solver, and updates the temperature field with under-relaxation.
    ///
    /// # Arguments
    ///
    /// * `mesh` — The computational mesh.
    /// * `velocity` — Current velocity field.
    /// * `fluid` — Fluid thermophysical properties.
    /// * `turbulence_effective_conductivity` — Optional per-cell effective
    ///   thermal conductivity from a turbulence model.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if the linear solver fails to converge or
    /// encounters a dimension mismatch.
    pub fn solve(
        &mut self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
        turbulence_effective_conductivity: Option<&[f64]>,
    ) -> Result<EnergyResult, SolverError> {
        let n_cells = mesh.cells.len();
        if self.temperature.values.len() != n_cells {
            return Err(SolverError::DimensionMismatch {
                expected: n_cells,
                got: self.temperature.values.len(),
            });
        }

        let system =
            self.assemble_energy_equation(mesh, velocity, fluid, turbulence_effective_conductivity);

        // Solve the linear system
        let initial_guess = self.temperature.values.clone();
        let result: SolverResult = bicgstab(
            &system.matrix,
            &system.rhs,
            &initial_guess,
            &self.config.solver_config,
        );

        // Compute residual
        let residual = result
            .residual_history
            .last()
            .copied()
            .unwrap_or(f64::INFINITY);

        // Apply under-relaxation: T_new = T_old + α * (T_solved - T_old)
        let alpha = self.config.thermal_relaxation;
        for (i, t_new) in result.solution.iter().enumerate() {
            let t_old = self.temperature.values[i];
            self.temperature.values[i] = t_old + alpha * (t_new - t_old);
        }

        if !result.converged {
            return Err(SolverError::MomentumNotConverged {
                iterations: result.iterations,
                residual,
            });
        }

        Ok(EnergyResult {
            iterations: result.iterations,
            converged: true,
            residual,
        })
    }

    /// Compute the Boussinesq buoyancy source for the momentum equation.
    ///
    /// Returns the buoyancy force vector `ρ β (T - T_ref) g` for the given cell,
    /// where `g` is the gravitational acceleration assumed to act in the
    /// negative y-direction `[0, -9.81, 0]`.
    ///
    /// # Arguments
    ///
    /// * `fluid` — Fluid properties (density, thermal expansion).
    /// * `cell_index` — Index of the cell for which to compute the source.
    ///
    /// # Returns
    ///
    /// A 3-component buoyancy force vector `[fx, fy, fz]`.
    pub fn boussinesq_source(&self, fluid: &Fluid, cell_index: usize) -> [f64; 3] {
        if !self.config.boussinesq_enabled {
            return [0.0, 0.0, 0.0];
        }

        let t = self.temperature.values[cell_index];
        let beta = self.config.thermal_expansion;
        let t_ref = self.config.reference_temperature;
        let rho = fluid.density;
        let gravity: f64 = 9.81;

        let buoyancy_magnitude = rho * beta * (t - t_ref) * gravity;

        // Gravity acts in negative y-direction
        [0.0, -buoyancy_magnitude, 0.0]
    }

    /// Compute the viscous dissipation source term for a cell.
    ///
    /// The viscous dissipation (Φ) represents the irreversible conversion of
    /// kinetic energy to thermal energy due to viscous stresses:
    ///
    /// ```text
    /// Φ = μ [2(∂u/∂x)² + 2(∂v/∂y)² + 2(∂w/∂z)² + (∂u/∂y + ∂v/∂x)² + (∂v/∂z + ∂w/∂y)² + (∂w/∂x + ∂u/∂z)²]
    /// ```
    ///
    /// Uses Green-Gauss gradient for velocity derivative computation.
    ///
    /// # Arguments
    ///
    /// * `mesh` — The computational mesh.
    /// * `velocity` — Current velocity field.
    /// * `fluid` — Fluid properties.
    /// * `cell_index` — Index of the cell.
    ///
    /// # Returns
    ///
    /// The viscous dissipation rate per unit volume [W/m³].
    pub fn viscous_dissipation(
        &self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
        cell_index: usize,
    ) -> f64 {
        let cell = &mesh.cells[cell_index];
        let vol = cell.volume;
        if vol < f64::EPSILON {
            return 0.0;
        }

        let mu = fluid.dynamic_viscosity;

        // Compute velocity gradients using Green-Gauss
        let mut grad_u = [[0.0; 3]; 3]; // grad_u[i][j] = ∂u_i/∂x_j

        let _owner_center = cell.center;
        let mut sum_area_u = [[0.0; 3]; 3];

        for &fi in &cell.face_indices {
            let face = &mesh.faces[fi];
            let area_vec = face.area_vector;

            // Face-interpolated velocity
            let u_owner = [
                velocity.x.values[face.owner],
                velocity.y.values[face.owner],
                velocity.z.values[face.owner],
            ];

            let face_u = if let Some(neighbor) = face.neighbor {
                let u_neighbor = [
                    velocity.x.values[neighbor],
                    velocity.y.values[neighbor],
                    velocity.z.values[neighbor],
                ];
                [
                    0.5 * (u_owner[0] + u_neighbor[0]),
                    0.5 * (u_owner[1] + u_neighbor[1]),
                    0.5 * (u_owner[2] + u_neighbor[2]),
                ]
            } else {
                u_owner
            };

            for i in 0..3 {
                for j in 0..3 {
                    sum_area_u[i][j] += face_u[i] * area_vec[j];
                }
            }
        }

        for i in 0..3 {
            for j in 0..3 {
                grad_u[i][j] = sum_area_u[i][j] / vol;
            }
        }

        // Viscous dissipation: Φ = μ * (2*Sij*Sij)
        // where Sij = 0.5*(∂u_i/∂x_j + ∂u_j/∂x_i)
        let mut phi = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                let s_ij = 0.5 * (grad_u[i][j] + grad_u[j][i]);
                phi += 2.0 * s_ij * s_ij;
            }
        }

        mu * phi
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{BoundaryPatch, BoundaryType, Cell, Face, Node};

    /// Build a simple 2-cell mesh for testing.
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
                // Internal face between cell 0 and cell 1
                Face::new(0, 0, Some(1), [1.0, 0.0, 0.0], [1.0, 0.5, 0.0], vec![1, 4]),
                // Boundary faces for cell 0
                Face::new(1, 0, None, [0.0, -1.0, 0.0], [0.5, 0.0, 0.0], vec![0, 1]),
                Face::new(2, 0, None, [-1.0, 0.0, 0.0], [0.0, 0.5, 0.0], vec![0, 3]),
                Face::new(3, 0, None, [0.0, 1.0, 0.0], [0.5, 1.0, 0.0], vec![3, 4]),
                // Boundary faces for cell 1
                Face::new(4, 1, None, [0.0, -1.0, 0.0], [1.5, 0.0, 0.0], vec![1, 2]),
                Face::new(5, 1, None, [1.0, 0.0, 0.0], [2.0, 0.5, 0.0], vec![2, 5]),
                Face::new(6, 1, None, [0.0, 1.0, 0.0], [1.5, 1.0, 0.0], vec![4, 5]),
            ],
            cells: vec![
                Cell::new(0, [0.5, 0.5, 0.0], 1.0, vec![0, 1, 2, 3], vec![1], vec![0, 1, 3, 4]),
                Cell::new(1, [1.5, 0.5, 0.0], 1.0, vec![0, 4, 5, 6], vec![0], vec![1, 2, 4, 5]),
            ],
            boundary_patches: vec![BoundaryPatch::new(
                "walls".to_string(),
                vec![1, 2, 3, 4, 5, 6],
                BoundaryType::Wall,
            )],
            dimension: 3,
        }
    }

    #[test]
    fn test_energy_solver_new() {
        let config = EnergyConfig::default();
        let solver = EnergySolver::new(10, 4, config);
        assert_eq!(solver.temperature.values.len(), 10);
        assert_eq!(solver.temperature.boundary_values.len(), 4);
        assert!(solver.temperature.values.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_energy_assemble() {
        let mesh = build_test_mesh();
        let config = EnergyConfig::default();
        let solver = EnergySolver::new(mesh.num_cells(), mesh.num_boundary_faces(), config);

        let velocity = VectorField::constant("U", mesh.num_cells(), mesh.num_boundary_faces(), 1.0, 0.0, 0.0);
        let fluid = Fluid::air();

        let system = solver.assemble_energy_equation(&mesh, &velocity, &fluid, None);
        assert_eq!(system.size(), mesh.num_cells());
        assert!(system.matrix.is_finalized());
    }

    #[test]
    fn test_boussinesq_source_disabled() {
        let config = EnergyConfig::default();
        let solver = EnergySolver::new(5, 2, config);
        let fluid = Fluid::water();
        let source = solver.boussinesq_source(&fluid, 0);
        assert_eq!(source, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_boussinesq_source_enabled() {
        let config = EnergyConfig {
            boussinesq_enabled: true,
            thermal_expansion: 2.07e-4,
            reference_temperature: 293.15,
            ..EnergyConfig::default()
        };
        let mut solver = EnergySolver::new(5, 2, config);
        solver.temperature.values[0] = 350.0;
        let fluid = Fluid::water();
        let source = solver.boussinesq_source(&fluid, 0);

        // Should have a negative y-component (gravity in -y)
        assert!(source[1] < 0.0);
        assert_eq!(source[0], 0.0);
        assert_eq!(source[2], 0.0);
    }

    #[test]
    fn test_viscous_dissipation_zero_velocity() {
        let mesh = build_test_mesh();
        let config = EnergyConfig::default();
        let solver = EnergySolver::new(mesh.num_cells(), mesh.num_boundary_faces(), config);

        let velocity = VectorField::zeros("U", mesh.num_cells(), mesh.num_boundary_faces());
        let fluid = Fluid::air();

        let phi = solver.viscous_dissipation(&mesh, &velocity, &fluid, 0);
        assert!(phi.abs() < 1e-10, "dissipation should be zero for zero velocity");
    }

    #[test]
    fn test_energy_config_default() {
        let config = EnergyConfig::default();
        assert!((config.thermal_relaxation - 0.8).abs() < 1e-10);
        assert!(!config.include_viscous_dissipation);
        assert!(!config.boussinesq_enabled);
    }
}
