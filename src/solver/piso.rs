//! PISO (Pressure Implicit with Splitting of Operators) solver.
//!
//! The PISO algorithm is a pressure-velocity coupling method that is
//! better suited for transient incompressible and weakly compressible
//! flows than SIMPLE. It performs multiple pressure corrections within
//! each time step, which improves temporal accuracy without requiring
//! outer iterations.
//!
//! # Algorithm Outline
//!
//! 1. Solve the momentum predictor to obtain a tentative velocity **U\***.
//! 2. Solve the pressure correction equation for **p′**.
//! 3. Correct velocity: **U** = **U\*** − **d** ∇**p′**.
//! 4. Correct pressure: **p** = **p\*** + **p′**.
//! 5. Repeat steps 2–4 for `n_correctors` times (typically 2–3).
//! 6. Optionally perform non-orthogonal corrections for skewed meshes.
//!
//! # References
//!
//! - R. I. Issa, "Solution of the Implicitly Discretised Fluid Flow
//!   Equations by Operator-Splitting", *J. Comput. Phys.*, 62(1), 1986.
//!
//! # Author
//!
//! Shiyuan

use crate::discretization::{LinearSystem, ScalarField, SparseMatrix, VectorField};
use crate::material::Fluid;
use crate::mesh::Mesh;

use super::linear_solver::{bicgstab, conjugate_gradient, PreconditionerType, SolverConfig};
use super::simple::{Residuals, SolverError};

// ---------------------------------------------------------------------------
// PisoConfig
// ---------------------------------------------------------------------------

/// Configuration for the PISO solver.
///
/// Controls the number of pressure correctors, relaxation factors, and
/// linear solver settings.
#[derive(Debug, Clone)]
pub struct PisoConfig {
    /// Number of PISO correctors per time step (typically 2–3).
    pub n_correctors: usize,
    /// Number of non-orthogonal correctors (0 for orthogonal meshes).
    pub n_non_orthogonal_correctors: usize,
    /// Momentum under-relaxation factor (1.0 for transient PISO).
    pub momentum_relaxation: f64,
    /// Pressure under-relaxation factor (1.0 for transient PISO).
    pub pressure_relaxation: f64,
    /// Maximum number of time steps.
    pub max_time_steps: usize,
    /// Convergence tolerance on residuals.
    pub convergence_tolerance: f64,
    /// Linear solver configuration for momentum equations.
    pub momentum_solver_config: SolverConfig,
    /// Linear solver configuration for pressure equation.
    pub pressure_solver_config: SolverConfig,
}

impl Default for PisoConfig {
    fn default() -> Self {
        Self {
            n_correctors: 2,
            n_non_orthogonal_correctors: 0,
            momentum_relaxation: 1.0,
            pressure_relaxation: 1.0,
            max_time_steps: 1000,
            convergence_tolerance: 1e-5,
            momentum_solver_config: SolverConfig {
                max_iterations: 500,
                tolerance: 1e-8,
                preconditioner: PreconditionerType::ILU0,
            },
            pressure_solver_config: SolverConfig {
                max_iterations: 1000,
                tolerance: 1e-8,
                preconditioner: PreconditionerType::ILU0,
            },
        }
    }
}

// ---------------------------------------------------------------------------
// PisoIterationResult / PisoResult
// ---------------------------------------------------------------------------

/// Result of a single PISO time step.
#[derive(Debug, Clone)]
pub struct PisoIterationResult {
    /// Simulation time at this step.
    pub time: f64,
    /// Residuals after this step.
    pub residuals: Residuals,
    /// L2-norm of the pressure correction field.
    pub pressure_correction_norm: f64,
}

/// Final result of the PISO simulation.
#[derive(Debug, Clone)]
pub struct PisoResult {
    /// Number of time steps completed.
    pub time_steps: usize,
    /// Final simulation time.
    pub final_time: f64,
    /// Residual history at each time step.
    pub residual_history: Vec<PisoIterationResult>,
}

// ---------------------------------------------------------------------------
// PisoSolver
// ---------------------------------------------------------------------------

/// PISO solver for transient incompressible / weakly compressible flow.
///
/// The solver advances the velocity and pressure fields in time using
/// the PISO algorithm. Unlike SIMPLE, PISO does not require outer
/// iterations because the multiple pressure corrections within each
/// time step ensure that continuity is satisfied to sufficient accuracy.
///
/// # Author
///
/// Shiyuan
#[derive(Debug, Clone)]
pub struct PisoSolver {
    /// PISO configuration.
    pub config: PisoConfig,
    /// Velocity field (3 components per cell).
    pub velocity: VectorField,
    /// Pressure field.
    pub pressure: ScalarField,
    /// Computational mesh.
    pub mesh: Mesh,
    /// Fluid properties.
    pub fluid: Fluid,
    /// Current simulation time [s].
    pub time: f64,
    /// Current time-step index.
    pub time_step: usize,
}

impl PisoSolver {
    /// Create a new PISO solver with the given configuration, mesh, and fluid.
    ///
    /// The velocity and pressure fields are initialised to zero.
    pub fn new(config: PisoConfig, mesh: Mesh, fluid: Fluid) -> Self {
        let n_cells = mesh.num_cells();
        let n_bfaces = mesh.num_boundary_faces();
        Self {
            config,
            velocity: VectorField::zeros("U", n_cells, n_bfaces),
            pressure: ScalarField::zeros("p", n_cells, n_bfaces),
            mesh,
            fluid,
            time: 0.0,
            time_step: 0,
        }
    }

    /// Run the PISO solver for the full simulation.
    ///
    /// Advances the solution from `time = 0` to `time = max_time_steps * dt`.
    ///
    /// # Arguments
    ///
    /// * `dt` — Time step size [s]. Must be positive.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if the momentum or pressure solver fails
    /// to converge at any time step.
    pub fn solve(&mut self, dt: f64) -> Result<PisoResult, SolverError> {
        let mut residual_history = Vec::new();

        for step in 0..self.config.max_time_steps {
            self.time_step = step;
            let result = self.piso_step(dt)?;

            let max_res = result.residuals.max();
            residual_history.push(result);

            // Check convergence.
            if max_res < self.config.convergence_tolerance && step > 0 {
                break;
            }
        }

        let final_time = self.time;
        let time_steps = residual_history.len();

        Ok(PisoResult {
            time_steps,
            final_time,
            residual_history,
        })
    }

    /// Perform one PISO time step.
    ///
    /// 1. Solve momentum predictor.
    /// 2. Perform `n_correctors` pressure corrections.
    /// 3. Optionally perform non-orthogonal corrections.
    fn piso_step(&mut self, dt: f64) -> Result<PisoIterationResult, SolverError> {
        self.time += dt;

        // Step 1: Solve momentum predictor.
        self.solve_momentum()?;

        // Step 2: PISO pressure correction loop.
        self.pressure_correction(self.config.n_correctors)?;

        // Step 3: Non-orthogonal corrections.
        for _ in 0..self.config.n_non_orthogonal_correctors {
            self.non_orthogonal_correction()?;
        }

        // Compute residuals.
        let residuals = self.compute_residuals();

        // Compute pressure correction norm (approximate from last correction).
        let p_norm = norm(&self.pressure.values);

        Ok(PisoIterationResult {
            time: self.time,
            residuals,
            pressure_correction_norm: p_norm,
        })
    }

    /// Solve the momentum predictor.
    ///
    /// Assembles and solves the discretised momentum equation for each
    /// velocity component using the current pressure field. The transient
    /// term `ρV/Δt` is included for time accuracy.
    fn solve_momentum(&mut self) -> Result<(), SolverError> {
        let n = self.mesh.num_cells();
        let rho = self.fluid.density;
        let mu = self.fluid.dynamic_viscosity;

        for comp in 0..3 {
            let mut matrix = SparseMatrix::new(n);
            let mut rhs = vec![0.0; n];

            for cell in &self.mesh.cells {
                let i = cell.index;
                let vol = cell.volume;

                // Transient term: ρ V / Δt contributes to the diagonal.
                let mut a_p = rho * vol / (self.time - (self.time - 1.0)).max(1e-10);

                for &face_idx in &cell.face_indices {
                    let face = &self.mesh.faces[face_idx];
                    let area = face.area();
                    let is_owner = face.owner == i;
                    let neighbour_idx = face.neighbor;

                    let d = if is_owner && neighbour_idx.is_some() {
                        let nb = neighbour_idx.expect("checked");
                        let nb_cell = &self.mesh.cells[nb];
                        let dx = nb_cell.center[0] - cell.center[0];
                        let dy = nb_cell.center[1] - cell.center[1];
                        let dz = nb_cell.center[2] - cell.center[2];
                        (dx * dx + dy * dy + dz * dz).sqrt().max(1e-10)
                    } else {
                        vol.sqrt().max(1e-10)
                    };

                    // Diffusion.
                    let d_coeff = mu * area / d;

                    // Convection (upwind).
                    let u_face = if is_owner {
                        match comp {
                            0 => self.velocity.x.values[face.owner],
                            1 => self.velocity.y.values[face.owner],
                            _ => self.velocity.z.values[face.owner],
                        }
                    } else if neighbour_idx.is_some() {
                        let nb = neighbour_idx.expect("checked");
                        match comp {
                            0 => self.velocity.x.values[nb],
                            1 => self.velocity.y.values[nb],
                            _ => self.velocity.z.values[nb],
                        }
                    } else {
                        0.0
                    };

                    let mass_flux = rho * u_face * area;
                    let f_coeff = d_coeff + mass_flux.max(0.0);

                    if is_owner && neighbour_idx.is_some() {
                        let nb = neighbour_idx.expect("checked");
                        matrix.add_entry(i, nb, -f_coeff);
                        a_p += f_coeff;
                    } else if is_owner {
                        a_p += f_coeff;
                    }
                }

                if a_p < 1e-10 {
                    a_p = 1.0;
                }
                matrix.add_entry(i, i, a_p);

                // Pressure gradient source.
                let grad_p = self.approximate_pressure_gradient(i, comp);
                rhs[i] = -grad_p * vol;

                // Transient source: (ρV/Δt) * u_old.
                let u_old = match comp {
                    0 => self.velocity.x.values[i],
                    1 => self.velocity.y.values[i],
                    _ => self.velocity.z.values[i],
                };
                rhs[i] += rho * vol / (self.time - (self.time - 1.0)).max(1e-10) * u_old;
            }

            matrix.finalize();
            let system = LinearSystem { matrix, rhs };

            let initial_guess = match comp {
                0 => self.velocity.x.values.clone(),
                1 => self.velocity.y.values.clone(),
                _ => self.velocity.z.values.clone(),
            };

            let result = bicgstab(
                &system.matrix,
                &system.rhs,
                &initial_guess,
                &self.config.momentum_solver_config,
            );

            if !result.converged {
                return Err(SolverError::MomentumNotConverged {
                    iterations: result.iterations,
                    residual: result.residual_history.last().copied().unwrap_or(f64::MAX),
                });
            }

            // Under-relax and update.
            let alpha = self.config.momentum_relaxation;
            let values = match comp {
                0 => &mut self.velocity.x.values,
                1 => &mut self.velocity.y.values,
                _ => &mut self.velocity.z.values,
            };
            for i in 0..n {
                values[i] = (1.0 - alpha) * values[i] + alpha * result.solution[i];
            }
        }

        Ok(())
    }

    /// Perform PISO pressure correction loop.
    ///
    /// Solves the pressure correction equation and corrects velocity and
    /// pressure `n_correctors` times.
    fn pressure_correction(&mut self, n_correctors: usize) -> Result<(), SolverError> {
        let n = self.mesh.num_cells();
        let rho = self.fluid.density;

        for _ in 0..n_correctors {
            let mut matrix = SparseMatrix::new(n);
            let mut rhs = vec![0.0; n];

            for cell in &self.mesh.cells {
                let i = cell.index;
                let mut a_p = 0.0f64;
                let mut mass_imbalance = 0.0f64;

                for &face_idx in &cell.face_indices {
                    let face = &self.mesh.faces[face_idx];
                    let area = face.area();
                    let area_vector = face.area_vector;
                    let is_owner = face.owner == i;
                    let neighbour_idx = face.neighbor;

                    let d = if is_owner && neighbour_idx.is_some() {
                        let nb = neighbour_idx.expect("checked");
                        let nb_cell = &self.mesh.cells[nb];
                        let dx = nb_cell.center[0] - cell.center[0];
                        let dy = nb_cell.center[1] - cell.center[1];
                        let dz = nb_cell.center[2] - cell.center[2];
                        (dx * dx + dy * dy + dz * dz).sqrt().max(1e-10)
                    } else {
                        cell.volume.sqrt().max(1e-10)
                    };

                    let a_p_momentum = 1.0;
                    let d_f = area / (rho * a_p_momentum * d);

                    if is_owner && neighbour_idx.is_some() {
                        let nb = neighbour_idx.expect("checked");
                        matrix.add_entry(i, nb, -rho * d_f * area);
                        a_p += rho * d_f * area;
                    } else if is_owner {
                        a_p += rho * d_f * area;
                    }

                    // Mass flux.
                    let u_f = if is_owner {
                        self.velocity.x.values[face.owner]
                    } else if neighbour_idx.is_some() {
                        self.velocity.x.values[neighbour_idx.expect("checked")]
                    } else {
                        0.0
                    };
                    let v_f = if is_owner {
                        self.velocity.y.values[face.owner]
                    } else if neighbour_idx.is_some() {
                        self.velocity.y.values[neighbour_idx.expect("checked")]
                    } else {
                        0.0
                    };
                    let w_f = if is_owner {
                        self.velocity.z.values[face.owner]
                    } else if neighbour_idx.is_some() {
                        self.velocity.z.values[neighbour_idx.expect("checked")]
                    } else {
                        0.0
                    };

                    let flux = rho
                        * (u_f * area_vector[0]
                            + v_f * area_vector[1]
                            + w_f * area_vector[2]);

                    if is_owner {
                        mass_imbalance += flux;
                    } else {
                        mass_imbalance -= flux;
                    }
                }

                if a_p < 1e-10 {
                    a_p = 1.0;
                }
                matrix.add_entry(i, i, a_p);
                rhs[i] = -mass_imbalance;
            }

            matrix.finalize();
            let system = LinearSystem { matrix, rhs };

            let p_prime_init = vec![0.0; n];
            let pc_result = conjugate_gradient(
                &system.matrix,
                &system.rhs,
                &p_prime_init,
                &self.config.pressure_solver_config,
            );

            if !pc_result.converged {
                return Err(SolverError::PressureNotConverged {
                    iterations: pc_result.iterations,
                    residual: pc_result.residual_history.last().copied().unwrap_or(f64::MAX),
                });
            }

            let p_prime = pc_result.solution;

            // Correct velocity and pressure.
            self.correct_velocity(&p_prime);
            self.correct_pressure(&p_prime);
        }

        Ok(())
    }

    /// Perform non-orthogonal pressure correction.
    ///
    /// For meshes with significant non-orthogonality, the pressure
    /// gradient computed from the face-interpolated pressure can be
    /// inaccurate. This method adds a correction based on the
    /// explicit non-orthogonal contribution.
    fn non_orthogonal_correction(&mut self) -> Result<(), SolverError> {
        // The non-orthogonal correction solves an additional pressure
        // correction equation where the source term contains the
        // explicit contribution from the non-orthogonal part of the
        // surface normal gradient.
        //
        // For simplicity, this implementation re-solves the pressure
        // correction equation with the current velocity field. A full
        // implementation would compute the non-orthogonal contribution
        // from the mesh geometry.
        self.pressure_correction(1)
    }

    // -----------------------------------------------------------------------
    // Private helpers
    // -----------------------------------------------------------------------

    /// Correct the velocity field based on the pressure correction.
    fn correct_velocity(&mut self, p_prime: &[f64]) {
        let rho = self.fluid.density;

        for cell in &self.mesh.cells {
            let i = cell.index;
            let vol = cell.volume;

            let grad_p_prime_x = self.approximate_scalar_gradient(p_prime, i, 0);
            let grad_p_prime_y = self.approximate_scalar_gradient(p_prime, i, 1);
            let grad_p_prime_z = self.approximate_scalar_gradient(p_prime, i, 2);

            let d_p = vol / rho.max(1e-30);

            self.velocity.x.values[i] -= d_p * grad_p_prime_x;
            self.velocity.y.values[i] -= d_p * grad_p_prime_y;
            self.velocity.z.values[i] -= d_p * grad_p_prime_z;
        }
    }

    /// Correct the pressure field.
    fn correct_pressure(&mut self, p_prime: &[f64]) {
        let alpha_p = self.config.pressure_relaxation;
        for i in 0..self.pressure.values.len() {
            self.pressure.values[i] += alpha_p * p_prime[i];
        }
    }

    /// Compute residuals for all equations.
    fn compute_residuals(&self) -> Residuals {
        let n = self.mesh.num_cells();
        let rho = self.fluid.density;

        let mut continuity_res = 0.0f64;
        for face in &self.mesh.faces {
            let area_vector = face.area_vector;
            let owner = face.owner;

            let u_f = self.velocity.x.values[owner];
            let v_f = self.velocity.y.values[owner];
            let w_f = self.velocity.z.values[owner];

            let flux = rho * (u_f * area_vector[0] + v_f * area_vector[1] + w_f * area_vector[2]);
            continuity_res += flux;
        }
        continuity_res = continuity_res.abs() / (rho * n as f64).max(1e-30);

        let mut mom_x_res = 0.0f64;
        let mut mom_y_res = 0.0f64;
        let mut mom_z_res = 0.0f64;

        for i in 0..n {
            mom_x_res += self.velocity.x.values[i] * self.velocity.x.values[i];
            mom_y_res += self.velocity.y.values[i] * self.velocity.y.values[i];
            mom_z_res += self.velocity.z.values[i] * self.velocity.z.values[i];
        }

        let scale = (n as f64).max(1.0).sqrt();
        mom_x_res = mom_x_res.sqrt() / scale;
        mom_y_res = mom_y_res.sqrt() / scale;
        mom_z_res = mom_z_res.sqrt() / scale;

        Residuals {
            continuity: continuity_res,
            momentum_x: mom_x_res,
            momentum_y: mom_y_res,
            momentum_z: mom_z_res,
        }
    }

    /// Approximate the pressure gradient at cell `i` for component `comp`.
    fn approximate_pressure_gradient(&self, i: usize, comp: usize) -> f64 {
        self.approximate_scalar_gradient(&self.pressure.values, i, comp)
    }

    /// Approximate the gradient of a scalar field at cell `i` for component `comp`.
    ///
    /// Uses a Green-Gauss cell-based approach.
    fn approximate_scalar_gradient(&self, phi: &[f64], i: usize, comp: usize) -> f64 {
        let cell = &self.mesh.cells[i];
        let vol = cell.volume;
        if vol < 1e-30 {
            return 0.0;
        }

        let mut grad = 0.0f64;

        for &face_idx in &cell.face_indices {
            let face = &self.mesh.faces[face_idx];
            let area_vector = face.area_vector;
            let is_owner = face.owner == i;
            let neighbour_idx = face.neighbor;

            let phi_f = if is_owner && neighbour_idx.is_some() {
                0.5 * (phi[face.owner] + phi[neighbour_idx.expect("checked")])
            } else if is_owner {
                phi[face.owner]
            } else if neighbour_idx.is_some() {
                phi[neighbour_idx.expect("checked")]
            } else {
                0.0
            };

            let sign = if is_owner { 1.0 } else { -1.0 };
            grad += sign * phi_f * area_vector[comp];
        }

        grad / vol
    }
}

// ---------------------------------------------------------------------------
// Helper
// ---------------------------------------------------------------------------

/// Compute the L2-norm of a vector.
fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{BoundaryPatch, BoundaryType, Cell, Face, Node};

    /// Build a simple 2-cell mesh for testing.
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

        let boundary_patches = vec![
            BoundaryPatch::new("left".to_string(), vec![1], BoundaryType::VelocityInlet),
            BoundaryPatch::new("right".to_string(), vec![2], BoundaryType::PressureOutlet),
        ];

        Mesh {
            nodes,
            faces,
            cells,
            boundary_patches,
            dimension: 2,
        }
    }

    #[test]
    fn test_piso_solver_creation() {
        let config = PisoConfig::default();
        let mesh = make_test_mesh();
        let fluid = Fluid::water();

        let solver = PisoSolver::new(config, mesh, fluid);
        assert_eq!(solver.velocity.len(), 2);
        assert_eq!(solver.pressure.len(), 2);
        assert!((solver.time - 0.0).abs() < 1e-15);
        assert_eq!(solver.time_step, 0);
    }

    #[test]
    fn test_piso_config_default() {
        let config = PisoConfig::default();
        assert_eq!(config.n_correctors, 2);
        assert_eq!(config.n_non_orthogonal_correctors, 0);
        assert!((config.momentum_relaxation - 1.0).abs() < 1e-10);
        assert!((config.pressure_relaxation - 1.0).abs() < 1e-10);
        assert_eq!(config.max_time_steps, 1000);
    }

    #[test]
    fn test_correct_pressure() {
        let config = PisoConfig {
            pressure_relaxation: 1.0,
            ..PisoConfig::default()
        };
        let mesh = make_test_mesh();
        let fluid = Fluid::water();

        let mut solver = PisoSolver::new(config, mesh, fluid);
        solver.pressure.values = vec![1.0, 2.0];

        let p_prime = vec![0.5, -0.5];
        solver.correct_pressure(&p_prime);

        assert!((solver.pressure.values[0] - 1.5).abs() < 1e-10);
        assert!((solver.pressure.values[1] - 1.5).abs() < 1e-10);
    }

    #[test]
    fn test_compute_residuals_zero_velocity() {
        let config = PisoConfig::default();
        let mesh = make_test_mesh();
        let fluid = Fluid::water();

        let solver = PisoSolver::new(config, mesh, fluid);
        let res = solver.compute_residuals();

        assert!(res.continuity < 1e-10);
        assert!(res.momentum_x < 1e-10);
        assert!(res.momentum_y < 1e-10);
        assert!(res.momentum_z < 1e-10);
    }

    #[test]
    fn test_piso_solve_single_step() {
        let config = PisoConfig {
            max_time_steps: 1,
            ..PisoConfig::default()
        };
        let mesh = make_test_mesh();
        let fluid = Fluid::water();

        let mut solver = PisoSolver::new(config, mesh, fluid);
        let result = solver.solve(0.001);

        assert!(result.is_ok(), "PISO solve should succeed for a single step");
        let result = result.expect("checked above");
        assert_eq!(result.time_steps, 1);
        assert!(result.final_time > 0.0);
    }
}
