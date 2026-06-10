//! VOF (Volume of Fluid) solver for two-phase immiscible flow.
//!
//! Implements the Volume of Fluid method for tracking the interface between
//! two immiscible fluids. The volume fraction α is advected by the flow:
//!
//! ```text
//! ∂α/∂t + ∇·(αU) + ∇·(α(1-α)U_r) = 0
//! ```
//!
//! The additional compression term `∇·(α(1-α)U_r)` helps maintain a sharp
//! interface by counteracting numerical diffusion.
//!
//! # Features
//!
//! - Interface compression for sharp interface representation
//! - Sub-cycling for improved advection accuracy
//! - Mixture property computation (density, viscosity)
//! - Alpha clipping to physical bounds [0, 1]
//!
//! # Author
//!
//! Shiyuan

use crate::discretization::{LinearSystem, ScalarField, VectorField};
use crate::mesh::Mesh;
use crate::solver::linear_solver::{bicgstab, PreconditionerType, SolverConfig, SolverResult};
use crate::solver::simple::SolverError;

// ---------------------------------------------------------------------------
// Phase properties
// ---------------------------------------------------------------------------

/// Thermophysical properties of a single phase.
#[derive(Debug, Clone)]
pub struct PhaseProperties {
    /// Density [kg/m³].
    pub density: f64,
    /// Dynamic viscosity [Pa·s].
    pub viscosity: f64,
    /// Specific heat capacity [J/(kg·K)].
    pub specific_heat: f64,
    /// Thermal conductivity [W/(m·K)].
    pub thermal_conductivity: f64,
}

impl Default for PhaseProperties {
    fn default() -> Self {
        Self {
            density: 1.0,
            viscosity: 1.0e-5,
            specific_heat: 1000.0,
            thermal_conductivity: 0.025,
        }
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the VOF solver.
#[derive(Debug, Clone)]
pub struct VofConfig {
    /// Interface compression velocity coefficient.
    ///
    /// Controls the strength of the compression term that sharpens the
    /// interface. A value of 1.0 is typical; higher values produce a
    /// sharper interface but may cause instability.
    pub interface_compression: f64,
    /// Linear solver configuration for the alpha transport equation.
    pub solver_config: SolverConfig,
    /// Number of sub-cycles for interface advection.
    ///
    /// Sub-cycling improves the accuracy of the interface advection by
    /// solving the alpha equation multiple times per time step with
    /// proportionally smaller time steps.
    pub n_sub_cycles: usize,
}

impl Default for VofConfig {
    fn default() -> Self {
        Self {
            interface_compression: 1.0,
            solver_config: SolverConfig {
                max_iterations: 1000,
                tolerance: 1e-8,
                preconditioner: PreconditionerType::ILU0,
            },
            n_sub_cycles: 1,
        }
    }
}

// ---------------------------------------------------------------------------
// Result type
// ---------------------------------------------------------------------------

/// Result of a VOF equation solve.
#[derive(Debug, Clone)]
pub struct VofResult {
    /// Number of linear solver iterations.
    pub iterations: usize,
    /// Whether the linear solver converged.
    pub converged: bool,
    /// Final residual norm.
    pub residual: f64,
}

// ---------------------------------------------------------------------------
// VofSolver
// ---------------------------------------------------------------------------

/// VOF (Volume of Fluid) solver for two-phase immiscible flow.
///
/// Tracks the interface between two fluids by advecting a volume fraction
/// field α, where α = 0 indicates phase 1 and α = 1 indicates phase 2.
/// Mixture properties are computed as linear combinations weighted by α.
///
/// # Example
///
/// ```ignore
/// use syfluid::solver::multiphase::{VofSolver, VofConfig, PhaseProperties};
/// use syfluid::material::Fluid;
/// use syfluid::mesh::Mesh;
/// use syfluid::discretization::VectorField;
///
/// let config = VofConfig::default();
/// let mut solver = VofSolver::new(mesh.num_cells(), mesh.num_boundary_faces(), config);
/// solver.set_phases(
///     PhaseProperties { density: 1.204, viscosity: 1.8e-5, ..Default::default() },
///     PhaseProperties { density: 998.2, viscosity: 1.0e-3, ..Default::default() },
/// );
/// let result = solver.solve(&mesh, &velocity)?;
/// ```
///
/// # Author
///
/// Shiyuan
pub struct VofSolver {
    /// Volume fraction field (0 = phase 1, 1 = phase 2).
    pub alpha: ScalarField,
    /// Properties of phase 1 (α = 0).
    pub phase1: PhaseProperties,
    /// Properties of phase 2 (α = 1).
    pub phase2: PhaseProperties,
    /// Solver configuration.
    pub config: VofConfig,
}

impl VofSolver {
    /// Create a new VOF solver.
    ///
    /// The volume fraction field is initialized to zero (pure phase 1).
    ///
    /// # Arguments
    ///
    /// * `n_cells` — Number of interior cells in the mesh.
    /// * `n_boundary_faces` — Number of boundary faces.
    /// * `config` — VOF solver configuration.
    pub fn new(n_cells: usize, n_boundary_faces: usize, config: VofConfig) -> Self {
        Self {
            alpha: ScalarField::zeros("alpha", n_cells, n_boundary_faces),
            phase1: PhaseProperties::default(),
            phase2: PhaseProperties::default(),
            config,
        }
    }

    /// Set the properties of the two phases.
    ///
    /// # Arguments
    ///
    /// * `phase1` — Properties of phase 1 (α = 0).
    /// * `phase2` — Properties of phase 2 (α = 1).
    pub fn set_phases(&mut self, phase1: PhaseProperties, phase2: PhaseProperties) {
        self.phase1 = phase1;
        self.phase2 = phase2;
    }

    /// Assemble the alpha transport equation: ∂α/∂t + ∇·(αU) + ∇·(α(1-α)U_r) = 0
    ///
    /// Constructs the linear system arising from FVM discretization of the
    /// VOF transport equation. The convection term uses upwind differencing
    /// for boundedness, and the compression term uses the interface
    /// compression velocity to sharpen the interface.
    ///
    /// # Arguments
    ///
    /// * `mesh` — The computational mesh.
    /// * `velocity` — Current velocity field.
    ///
    /// # Returns
    ///
    /// The assembled [`LinearSystem`] ready for solving.
    pub fn assemble_alpha_equation(
        &self,
        mesh: &Mesh,
        velocity: &VectorField,
    ) -> LinearSystem {
        let n_cells = mesh.cells.len();
        let mut system = LinearSystem::new(n_cells);

        // Compute compression velocity field
        let u_r = self.compression_velocity(mesh, velocity);

        for face in &mesh.faces {
            let owner = face.owner;
            let area = face.area();
            if area < f64::EPSILON {
                continue;
            }

            // Face velocity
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

            // Volume flux at face: φ = U · Sf
            let vol_flux = face_vel[0] * face.area_vector[0]
                + face_vel[1] * face.area_vector[1]
                + face_vel[2] * face.area_vector[2];

            // Compression velocity at face
            let ur_owner = [u_r.x.values[owner], u_r.y.values[owner], u_r.z.values[owner]];
            let face_ur = if let Some(neighbor) = face.neighbor {
                let ur_neighbor = [
                    u_r.x.values[neighbor],
                    u_r.y.values[neighbor],
                    u_r.z.values[neighbor],
                ];
                [
                    0.5 * (ur_owner[0] + ur_neighbor[0]),
                    0.5 * (ur_owner[1] + ur_neighbor[1]),
                    0.5 * (ur_owner[2] + ur_neighbor[2]),
                ]
            } else {
                ur_owner
            };

            // Compression flux: φ_r = U_r · Sf
            let comp_flux = face_ur[0] * face.area_vector[0]
                + face_ur[1] * face.area_vector[1]
                + face_ur[2] * face.area_vector[2];

            if let Some(neighbor) = face.neighbor {
                // Alpha at owner and neighbor
                let alpha_owner = self.alpha.values[owner];
                let alpha_neighbor = self.alpha.values[neighbor];

                // Upwind alpha for convection
                let alpha_upwind_conv = if vol_flux >= 0.0 {
                    alpha_owner
                } else {
                    alpha_neighbor
                };

                // Compression term: α(1-α) — use upwind for α and average for (1-α)
                let alpha_face = 0.5 * (alpha_owner + alpha_neighbor);
                let one_minus_alpha_face = 1.0 - alpha_face;
                let alpha_upwind_comp = if comp_flux >= 0.0 {
                    alpha_owner
                } else {
                    alpha_neighbor
                };

                // Net flux contributions
                // Convection: ∇·(αU) → upwind
                // Compression: ∇·(α(1-α)U_r) → upwind on α, central on (1-α)
                let _total_flux_conv = vol_flux * alpha_upwind_conv;
                let _total_flux_comp = comp_flux * alpha_upwind_comp * one_minus_alpha_face;

                // Distribute to matrix coefficients
                // For owner cell: positive flux leaves, negative flux enters
                if vol_flux >= 0.0 {
                    system.matrix.add_entry(owner, owner, vol_flux);
                } else {
                    system.matrix.add_entry(owner, neighbor, vol_flux);
                }

                if comp_flux >= 0.0 {
                    system.matrix.add_entry(owner, owner, comp_flux * one_minus_alpha_face);
                } else {
                    system.matrix.add_entry(owner, neighbor, comp_flux * one_minus_alpha_face);
                }

                // For neighbor cell: opposite sign
                if vol_flux >= 0.0 {
                    system.matrix.add_entry(neighbor, owner, -vol_flux);
                } else {
                    system.matrix.add_entry(neighbor, neighbor, -vol_flux);
                }

                if comp_flux >= 0.0 {
                    system.matrix.add_entry(neighbor, owner, -comp_flux * one_minus_alpha_face);
                } else {
                    system.matrix.add_entry(neighbor, neighbor, -comp_flux * one_minus_alpha_face);
                }
            } else {
                // Boundary face: only convection contributes
                let alpha_boundary = self.alpha.boundary_values.get(face.index).copied().unwrap_or(0.0);

                if vol_flux >= 0.0 {
                    system.matrix.add_entry(owner, owner, vol_flux);
                } else {
                    system.rhs[owner] -= vol_flux * alpha_boundary;
                }
            }
        }

        system.matrix.finalize();
        system
    }

    /// Solve the VOF equation.
    ///
    /// Assembles and solves the alpha transport equation, then clips the
    /// volume fraction to [0, 1]. If sub-cycling is configured, the
    /// equation is solved multiple times per call.
    ///
    /// # Arguments
    ///
    /// * `mesh` — The computational mesh.
    /// * `velocity` — Current velocity field.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if the linear solver fails to converge or
    /// encounters a dimension mismatch.
    pub fn solve(
        &mut self,
        mesh: &Mesh,
        velocity: &VectorField,
    ) -> Result<VofResult, SolverError> {
        let n_cells = mesh.cells.len();
        if self.alpha.values.len() != n_cells {
            return Err(SolverError::DimensionMismatch {
                expected: n_cells,
                got: self.alpha.values.len(),
            });
        }

        let mut total_iterations = 0;
        let mut final_converged = true;
        let mut final_residual = 0.0;

        let n_sub = self.config.n_sub_cycles.max(1);

        for _ in 0..n_sub {
            let system = self.assemble_alpha_equation(mesh, velocity);

            let initial_guess = self.alpha.values.clone();
            let result: SolverResult = bicgstab(
                &system.matrix,
                &system.rhs,
                &initial_guess,
                &self.config.solver_config,
            );

            let residual = result.residual_history.last().copied().unwrap_or(f64::INFINITY);

            // Update alpha field
            for (i, a_new) in result.solution.iter().enumerate() {
                self.alpha.values[i] = *a_new;
            }

            total_iterations += result.iterations;
            final_residual = residual;

            if !result.converged {
                final_converged = false;
            }
        }

        // Clip alpha to physical bounds
        self.clip_alpha();

        if !final_converged {
            return Err(SolverError::MomentumNotConverged {
                iterations: total_iterations,
                residual: final_residual,
            });
        }

        Ok(VofResult {
            iterations: total_iterations,
            converged: true,
            residual: final_residual,
        })
    }

    /// Compute the mixture density at a cell.
    ///
    /// Uses linear interpolation: ρ_mix = α·ρ₂ + (1-α)·ρ₁
    ///
    /// # Arguments
    ///
    /// * `cell_index` — Index of the cell.
    ///
    /// # Returns
    ///
    /// The mixture density [kg/m³].
    pub fn mixture_density(&self, cell_index: usize) -> f64 {
        let a = self.alpha.values[cell_index];
        a * self.phase2.density + (1.0 - a) * self.phase1.density
    }

    /// Compute the mixture dynamic viscosity at a cell.
    ///
    /// Uses linear interpolation: μ_mix = α·μ₂ + (1-α)·μ₁
    ///
    /// # Arguments
    ///
    /// * `cell_index` — Index of the cell.
    ///
    /// # Returns
    ///
    /// The mixture dynamic viscosity [Pa·s].
    pub fn mixture_viscosity(&self, cell_index: usize) -> f64 {
        let a = self.alpha.values[cell_index];
        a * self.phase2.viscosity + (1.0 - a) * self.phase1.viscosity
    }

    /// Compute the interface compression velocity field U_r.
    ///
    /// The compression velocity is proportional to the maximum velocity
    /// magnitude at the interface and acts to sharpen the interface:
    ///
    /// ```text
    /// U_r = c_α · |U|_max · n̂
    /// ```
    ///
    /// where `c_α` is the compression coefficient, `|U|_max` is the maximum
    /// velocity magnitude in the domain, and `n̂` is the interface normal
    /// computed from the gradient of α.
    ///
    /// # Arguments
    ///
    /// * `mesh` — The computational mesh.
    /// * `velocity` — Current velocity field.
    ///
    /// # Returns
    ///
    /// The compression velocity as a [`VectorField`].
    fn compression_velocity(
        &self,
        mesh: &Mesh,
        velocity: &VectorField,
    ) -> VectorField {
        let n_cells = mesh.cells.len();
        let n_bf = self.alpha.boundary_values.len();
        let mut u_r = VectorField::zeros("U_r", n_cells, n_bf);

        // Find maximum velocity magnitude in the domain
        let mut u_max = 0.0_f64;
        for i in 0..n_cells {
            let ux = velocity.x.values[i];
            let uy = velocity.y.values[i];
            let uz = velocity.z.values[i];
            let mag = (ux * ux + uy * uy + uz * uz).sqrt();
            if mag > u_max {
                u_max = mag;
            }
        }

        if u_max < f64::EPSILON {
            return u_r;
        }

        // Compute alpha gradient using Green-Gauss
        for (i, cell) in mesh.cells.iter().enumerate() {
            let vol = cell.volume;
            if vol < f64::EPSILON {
                continue;
            }

            let mut grad_alpha = [0.0; 3];

            for &fi in &cell.face_indices {
                let face = &mesh.faces[fi];
                let area_vec = face.area_vector;

                let alpha_owner = self.alpha.values[face.owner];
                let alpha_face = if let Some(neighbor) = face.neighbor {
                    let alpha_neighbor = self.alpha.values[neighbor];
                    0.5 * (alpha_owner + alpha_neighbor)
                } else {
                    alpha_owner
                };

                grad_alpha[0] += alpha_face * area_vec[0];
                grad_alpha[1] += alpha_face * area_vec[1];
                grad_alpha[2] += alpha_face * area_vec[2];
            }

            grad_alpha[0] /= vol;
            grad_alpha[1] /= vol;
            grad_alpha[2] /= vol;

            // Normalize gradient to get interface normal
            let grad_mag = (grad_alpha[0] * grad_alpha[0]
                + grad_alpha[1] * grad_alpha[1]
                + grad_alpha[2] * grad_alpha[2])
            .sqrt();

            if grad_mag > f64::EPSILON {
                let n_hat = [
                    grad_alpha[0] / grad_mag,
                    grad_alpha[1] / grad_mag,
                    grad_alpha[2] / grad_mag,
                ];

                // Compression velocity: U_r = c_α * |U|_max * n̂
                let c_alpha = self.config.interface_compression;
                u_r.x.values[i] = c_alpha * u_max * n_hat[0];
                u_r.y.values[i] = c_alpha * u_max * n_hat[1];
                u_r.z.values[i] = c_alpha * u_max * n_hat[2];
            }
        }

        u_r
    }

    /// Clip the volume fraction field to the physical range [0, 1].
    ///
    /// Numerical errors in the advection can cause α to slightly exceed
    /// the bounds [0, 1]. This method enforces the physical constraint.
    pub fn clip_alpha(&mut self) {
        for val in &mut self.alpha.values {
            if *val < 0.0 {
                *val = 0.0;
            } else if *val > 1.0 {
                *val = 1.0;
            }
        }
    }

    /// Identify interface cells where 0 < α < 1.
    ///
    /// Interface cells are those containing the fluid-fluid interface,
    /// where the volume fraction is strictly between 0 and 1.
    ///
    /// # Returns
    ///
    /// A vector of cell indices that contain the interface.
    pub fn interface_cells(&self) -> Vec<usize> {
        let tol = 1e-6;
        self.alpha
            .values
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| {
                if a > tol && a < 1.0 - tol {
                    Some(i)
                } else {
                    None
                }
            })
            .collect()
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
                Face::new(0, 0, Some(1), [1.0, 0.0, 0.0], [1.0, 0.5, 0.0], vec![1, 4]),
                Face::new(1, 0, None, [0.0, -1.0, 0.0], [0.5, 0.0, 0.0], vec![0, 1]),
                Face::new(2, 0, None, [-1.0, 0.0, 0.0], [0.0, 0.5, 0.0], vec![0, 3]),
                Face::new(3, 0, None, [0.0, 1.0, 0.0], [0.5, 1.0, 0.0], vec![3, 4]),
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
    fn test_vof_solver_new() {
        let config = VofConfig::default();
        let solver = VofSolver::new(10, 4, config);
        assert_eq!(solver.alpha.values.len(), 10);
        assert!(solver.alpha.values.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_set_phases() {
        let config = VofConfig::default();
        let mut solver = VofSolver::new(5, 2, config);

        let air = PhaseProperties {
            density: 1.204,
            viscosity: 1.8e-5,
            specific_heat: 1005.0,
            thermal_conductivity: 0.0262,
        };
        let water = PhaseProperties {
            density: 998.2,
            viscosity: 1.0e-3,
            specific_heat: 4182.0,
            thermal_conductivity: 0.6,
        };

        solver.set_phases(air, water);

        assert!((solver.phase1.density - 1.204).abs() < 1e-10);
        assert!((solver.phase2.density - 998.2).abs() < 1e-10);
    }

    #[test]
    fn test_mixture_density() {
        let config = VofConfig::default();
        let mut solver = VofSolver::new(5, 2, config);

        solver.phase1 = PhaseProperties {
            density: 1.204,
            ..Default::default()
        };
        solver.phase2 = PhaseProperties {
            density: 998.2,
            ..Default::default()
        };

        // α = 0 → pure phase 1
        solver.alpha.values[0] = 0.0;
        assert!((solver.mixture_density(0) - 1.204).abs() < 1e-10);

        // α = 1 → pure phase 2
        solver.alpha.values[1] = 1.0;
        assert!((solver.mixture_density(1) - 998.2).abs() < 1e-10);

        // α = 0.5 → 50/50 mix
        solver.alpha.values[2] = 0.5;
        let expected = 0.5 * 998.2 + 0.5 * 1.204;
        assert!((solver.mixture_density(2) - expected).abs() < 1e-10);
    }

    #[test]
    fn test_mixture_viscosity() {
        let config = VofConfig::default();
        let mut solver = VofSolver::new(5, 2, config);

        solver.phase1 = PhaseProperties {
            viscosity: 1.8e-5,
            ..Default::default()
        };
        solver.phase2 = PhaseProperties {
            viscosity: 1.0e-3,
            ..Default::default()
        };

        solver.alpha.values[0] = 0.0;
        assert!((solver.mixture_viscosity(0) - 1.8e-5).abs() < 1e-15);

        solver.alpha.values[1] = 1.0;
        assert!((solver.mixture_viscosity(1) - 1.0e-3).abs() < 1e-15);
    }

    #[test]
    fn test_clip_alpha() {
        let config = VofConfig::default();
        let mut solver = VofSolver::new(5, 2, config);

        solver.alpha.values[0] = -0.1;
        solver.alpha.values[1] = 0.5;
        solver.alpha.values[2] = 1.2;
        solver.alpha.values[3] = 0.0;
        solver.alpha.values[4] = 1.0;

        solver.clip_alpha();

        assert!((solver.alpha.values[0] - 0.0).abs() < 1e-15);
        assert!((solver.alpha.values[1] - 0.5).abs() < 1e-15);
        assert!((solver.alpha.values[2] - 1.0).abs() < 1e-15);
        assert!((solver.alpha.values[3] - 0.0).abs() < 1e-15);
        assert!((solver.alpha.values[4] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn test_interface_cells() {
        let config = VofConfig::default();
        let mut solver = VofSolver::new(5, 2, config);

        solver.alpha.values[0] = 0.0; // pure phase 1
        solver.alpha.values[1] = 0.5; // interface
        solver.alpha.values[2] = 1.0; // pure phase 2
        solver.alpha.values[3] = 0.3; // interface
        solver.alpha.values[4] = 0.0; // pure phase 1

        let interface = solver.interface_cells();
        assert_eq!(interface.len(), 2);
        assert!(interface.contains(&1));
        assert!(interface.contains(&3));
    }

    #[test]
    fn test_assemble_alpha_equation() {
        let mesh = build_test_mesh();
        let config = VofConfig::default();
        let solver = VofSolver::new(mesh.num_cells(), mesh.num_boundary_faces(), config);

        let velocity = VectorField::constant("U", mesh.num_cells(), mesh.num_boundary_faces(), 1.0, 0.0, 0.0);

        let system = solver.assemble_alpha_equation(&mesh, &velocity);
        assert_eq!(system.size(), mesh.num_cells());
        assert!(system.matrix.is_finalized());
    }

    #[test]
    fn test_vof_config_default() {
        let config = VofConfig::default();
        assert!((config.interface_compression - 1.0).abs() < 1e-10);
        assert_eq!(config.n_sub_cycles, 1);
    }
}
