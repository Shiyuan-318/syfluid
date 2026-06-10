//! SIMPLE (Semi-Implicit Method for Pressure-Linked Equations) algorithm.
//!
//! The SIMPLE algorithm is the most widely used pressure-velocity coupling
//! strategy for incompressible Navier-Stokes equations in finite volume CFD.
//! It iterates between solving momentum equations and a pressure correction
//! equation until both momentum and continuity are satisfied.
//!
//! # Algorithm Outline
//!
//! 1. Solve the momentum equations with the current pressure field to obtain
//!    a tentative velocity field **U\***.
//! 2. Assemble and solve the pressure correction equation for **p′**.
//! 3. Correct the velocity: **U** = **U\*** + **d** ∇**p′**.
//! 4. Correct the pressure: **p** = **p\*** + α_p **p′**.
//! 5. Check convergence; if not converged, go to step 1.
//!
//! # Author
//!
//! Shiyuan

use crate::discretization::{LinearSystem, ScalarField, SparseMatrix, VectorField};
use crate::material::Fluid;
use crate::mesh::Mesh;
use rayon::prelude::*;

use super::linear_solver::{bicgstab, conjugate_gradient, PreconditionerType, SolverConfig, SolverResult};

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors that can occur during the SIMPLE solution process.
#[derive(Debug, thiserror::Error)]
pub enum SolverError {
    /// The momentum solver failed to converge.
    #[error("momentum solver did not converge after {iterations} iterations (residual = {residual:.6e})")]
    MomentumNotConverged {
        /// Number of iterations attempted.
        iterations: usize,
        /// Final residual.
        residual: f64,
    },

    /// The pressure correction solver failed to converge.
    #[error("pressure correction solver did not converge after {iterations} iterations (residual = {residual:.6e})")]
    PressureNotConverged {
        /// Number of iterations attempted.
        iterations: usize,
        /// Final residual.
        residual: f64,
    },

    /// The SIMPLE algorithm failed to converge within the allowed outer iterations.
    #[error("SIMPLE did not converge after {iterations} outer iterations (continuity residual = {continuity_residual:.6e})")]
    SimpleNotConverged {
        /// Number of outer iterations.
        iterations: usize,
        /// Final continuity residual.
        continuity_residual: f64,
    },

    /// A dimension mismatch was detected.
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch {
        /// Expected dimension.
        expected: usize,
        /// Actual dimension.
        got: usize,
    },

    /// The linear system is singular or nearly singular.
    #[error("singular or near-singular system detected")]
    SingularSystem,

    /// Invalid configuration parameter.
    #[error("invalid configuration: {message}")]
    InvalidConfig {
        /// Description of the problem.
        message: String,
    },
}

// ---------------------------------------------------------------------------
// Configuration & result types
// ---------------------------------------------------------------------------

/// Configuration for the SIMPLE algorithm.
#[derive(Debug, Clone)]
pub struct SimpleConfig {
    /// Pressure under-relaxation factor α_p (typically 0.2–0.4).
    pub pressure_relaxation: f64,
    /// Momentum under-relaxation factor α_u (typically 0.5–0.8).
    pub momentum_relaxation: f64,
    /// Maximum number of outer SIMPLE iterations.
    pub max_outer_iterations: usize,
    /// Convergence tolerance on the normalised residual drop.
    pub convergence_tolerance: f64,
    /// Solver configuration for the momentum equations.
    pub momentum_solver_config: SolverConfig,
    /// Solver configuration for the pressure correction equation.
    pub pressure_solver_config: SolverConfig,
}

impl Default for SimpleConfig {
    fn default() -> Self {
        Self {
            pressure_relaxation: 0.3,
            momentum_relaxation: 0.7,
            max_outer_iterations: 1000,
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

/// Residuals for all transport equations.
#[derive(Debug, Clone, Default)]
pub struct Residuals {
    /// Continuity (mass conservation) residual.
    pub continuity: f64,
    /// X-momentum residual.
    pub momentum_x: f64,
    /// Y-momentum residual.
    pub momentum_y: f64,
    /// Z-momentum residual.
    pub momentum_z: f64,
}

impl Residuals {
    /// Maximum residual across all equations.
    pub fn max(&self) -> f64 {
        self.continuity
            .max(self.momentum_x)
            .max(self.momentum_y)
            .max(self.momentum_z)
    }
}

/// Result of a single SIMPLE iteration.
#[derive(Debug, Clone)]
pub struct IterationResult {
    /// Residuals after this iteration.
    pub residuals: Residuals,
    /// L2-norm of the pressure correction field.
    pub pressure_correction_norm: f64,
}

/// Final result of the SIMPLE algorithm.
#[derive(Debug, Clone)]
pub struct SimpleResult {
    /// Number of outer SIMPLE iterations performed.
    pub iterations: usize,
    /// Final residuals.
    pub final_residuals: Residuals,
    /// Whether the algorithm converged.
    pub converged: bool,
    /// Residual history at each outer iteration.
    pub residual_history: Vec<Residuals>,
}

// ---------------------------------------------------------------------------
// SIMPLE solver
// ---------------------------------------------------------------------------

/// SIMPLE algorithm solver for incompressible steady-state flows.
///
/// The solver iterates between momentum and pressure correction equations
/// until the residuals for all equations fall below the specified tolerance.
///
/// # Author
///
/// Shiyuan
#[derive(Debug, Clone)]
pub struct SimpleSolver {
    /// SIMPLE configuration.
    pub config: SimpleConfig,
    /// Velocity field (3 components per cell).
    pub velocity: VectorField,
    /// Pressure field.
    pub pressure: ScalarField,
    /// Computational mesh.
    pub mesh: Mesh,
    /// Fluid properties.
    pub fluid: Fluid,
}

impl SimpleSolver {
    /// Create a new SIMPLE solver with the given configuration, mesh, and fluid.
    ///
    /// The velocity and pressure fields are initialised to zero.
    pub fn new(config: SimpleConfig, mesh: Mesh, fluid: Fluid) -> Self {
        let n_cells = mesh.num_cells();
        let n_bfaces = mesh.num_boundary_faces();
        Self {
            config,
            velocity: VectorField::zeros("U", n_cells, n_bfaces),
            pressure: ScalarField::zeros("p", n_cells, n_bfaces),
            mesh,
            fluid,
        }
    }

    /// Run the SIMPLE algorithm to convergence.
    ///
    /// Iterates the SIMPLE loop until either the convergence tolerance is met
    /// or the maximum number of outer iterations is reached.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::SimpleNotConverged`] if the maximum number of
    /// iterations is exhausted without meeting the tolerance.
    pub fn solve(&mut self) -> Result<SimpleResult, SolverError> {
        let mut residual_history: Vec<Residuals> = Vec::new();
        let mut converged = false;
        let mut iter = 0;

        for _ in 0..self.config.max_outer_iterations {
            let result = self.simple_iteration()?;
            residual_history.push(result.residuals.clone());
            iter += 1;

            let max_res = result.residuals.max();
            if max_res < self.config.convergence_tolerance {
                converged = true;
                break;
            }
        }

        let final_residuals = residual_history.last().cloned().unwrap_or_default();

        if converged {
            Ok(SimpleResult {
                iterations: iter,
                final_residuals,
                converged: true,
                residual_history,
            })
        } else {
            Err(SolverError::SimpleNotConverged {
                iterations: iter,
                continuity_residual: final_residuals.continuity,
            })
        }
    }

    /// Perform one iteration of the SIMPLE algorithm.
    ///
    /// # Steps
    ///
    /// 1. Solve momentum equations (Ux, Uy, Uz) with current pressure.
    /// 2. Assemble and solve the pressure correction equation.
    /// 3. Correct velocity and pressure fields.
    /// 4. Compute residuals.
    fn simple_iteration(&mut self) -> Result<IterationResult, SolverError> {
        let n = self.mesh.num_cells();

        // --- Step 1: Solve momentum equations ---
        let mut momentum_residuals = [0.0f64; 3];

        for comp in 0..3 {
            let system = self.assemble_momentum(comp);
            let initial_guess = match comp {
                0 => self.velocity.x.values.clone(),
                1 => self.velocity.y.values.clone(),
                _ => self.velocity.z.values.clone(),
            };

            let result = self.solve_linear_system(&system, &initial_guess, true)?;

            if !result.converged {
                return Err(SolverError::MomentumNotConverged {
                    iterations: result.iterations,
                    residual: *result.residual_history.last().unwrap_or(&f64::MAX),
                });
            }

            // Under-relax velocity
            let alpha_u = self.config.momentum_relaxation;
            match comp {
                0 => {
                    for i in 0..n {
                        self.velocity.x.values[i] =
                            (1.0 - alpha_u) * self.velocity.x.values[i] + alpha_u * result.solution[i];
                    }
                }
                1 => {
                    for i in 0..n {
                        self.velocity.y.values[i] =
                            (1.0 - alpha_u) * self.velocity.y.values[i] + alpha_u * result.solution[i];
                    }
                }
                _ => {
                    for i in 0..n {
                        self.velocity.z.values[i] =
                            (1.0 - alpha_u) * self.velocity.z.values[i] + alpha_u * result.solution[i];
                    }
                }
            }

            momentum_residuals[comp] = *result.residual_history.last().unwrap_or(&0.0);
        }

        // --- Step 2: Assemble and solve pressure correction equation ---
        let pc_system = self.assemble_pressure_correction();
        let p_prime_init = vec![0.0; n];
        let pc_result = self.solve_linear_system(&pc_system, &p_prime_init, false)?;

        if !pc_result.converged {
            return Err(SolverError::PressureNotConverged {
                iterations: pc_result.iterations,
                residual: *pc_result.residual_history.last().unwrap_or(&f64::MAX),
            });
        }

        let p_prime = pc_result.solution;
        let p_prime_norm = norm(&p_prime);

        // --- Step 3: Correct velocity and pressure ---
        self.correct_velocity(&p_prime);
        self.correct_pressure(&p_prime);

        // --- Step 4: Compute residuals ---
        let residuals = self.compute_residuals();
        // Override momentum residuals with the values from the linear solver
        let residuals = Residuals {
            continuity: residuals.continuity,
            momentum_x: momentum_residuals[0],
            momentum_y: momentum_residuals[1],
            momentum_z: momentum_residuals[2],
        };

        Ok(IterationResult {
            residuals,
            pressure_correction_norm: p_prime_norm,
        })
    }

    /// Assemble the momentum equation for one velocity component.
    ///
    /// The momentum equation in discretised form is:
    ///
    /// ```text
    /// a_P u_P = Σ a_nb u_nb + S_P - ∇p · V
    /// ```
    ///
    /// where the sum is over neighbour cells, `S_P` is the source term, and
    /// the pressure gradient is treated explicitly.
    ///
    /// # Arguments
    ///
    /// * `component` — Velocity component index (0 = x, 1 = y, 2 = z).
    ///
    /// # Returns
    ///
    /// The assembled [`LinearSystem`] for the requested momentum component.
    fn assemble_momentum(&self, component: usize) -> LinearSystem {
        let n = self.mesh.num_cells();
        let mut matrix = SparseMatrix::new(n);
        let mut rhs = vec![0.0; n];

        let rho = self.fluid.density;
        let mu = self.fluid.dynamic_viscosity;

        for cell in &self.mesh.cells {
            let i = cell.index;
            let vol = cell.volume;

            // Diagonal coefficient: a_P = Σ |a_nb| + ρ V / Δt (steady-state: no transient)
            let mut a_p = 0.0f64;

            // Loop over faces of this cell
            for &face_idx in &cell.face_indices {
                let face = &self.mesh.faces[face_idx];
                let area = face.area();
                let _area_vector = face.area_vector;

                let is_owner = face.owner == i;
                let neighbour_idx = face.neighbor;

                // Distance between cell centres (approximate)
                let d = if is_owner && neighbour_idx.is_some() {
                    let nb = neighbour_idx.unwrap();
                    let nb_cell = &self.mesh.cells[nb];
                    let dx = nb_cell.center[0] - cell.center[0];
                    let dy = nb_cell.center[1] - cell.center[1];
                    let dz = nb_cell.center[2] - cell.center[2];
                    (dx * dx + dy * dy + dz * dz).sqrt().max(1e-10)
                } else {
                    // Boundary face: half-distance approximation
                    vol.sqrt().max(1e-10)
                };

                // Diffusion coefficient
                let d_coeff = mu * area / d;

                // Convection coefficient (upwind)
                let u_face = if is_owner {
                    match component {
                        0 => self.velocity.x.values[face.owner],
                        1 => self.velocity.y.values[face.owner],
                        _ => self.velocity.z.values[face.owner],
                    }
                } else if neighbour_idx.is_some() {
                    let nb = neighbour_idx.unwrap();
                    match component {
                        0 => self.velocity.x.values[nb],
                        1 => self.velocity.y.values[nb],
                        _ => self.velocity.z.values[nb],
                    }
                } else {
                    0.0
                };

                let mass_flux = rho * u_face * area;
                let f_coeff = if mass_flux > 0.0 {
                    d_coeff + mass_flux.max(0.0)
                } else {
                    d_coeff
                };

                if is_owner && neighbour_idx.is_some() {
                    // Internal face: off-diagonal contribution
                    let nb = neighbour_idx.unwrap();
                    matrix.add_entry(i, nb, -f_coeff);
                    a_p += f_coeff;
                } else if is_owner {
                    // Boundary face (owner side)
                    a_p += f_coeff;
                }
            }

            // Set diagonal
            if a_p < 1e-10 {
                a_p = 1.0; // Prevent zero diagonal
            }
            matrix.add_entry(i, i, a_p);

            // Pressure gradient source term: S = -∇p · V
            let grad_p_component = self.approximate_pressure_gradient(i, component);
            rhs[i] = -grad_p_component * vol;
        }

        matrix.finalize();
        LinearSystem { matrix, rhs }
    }

    /// Assemble the pressure correction equation.
    ///
    /// The pressure correction equation is derived from the continuity equation
    /// by substituting the velocity correction formula:
    ///
    /// ```text
    /// a_P p'_P = Σ a_nb p'_nb + b
    /// ```
    ///
    /// where `b` is the mass imbalance from the tentative velocity field.
    fn assemble_pressure_correction(&self) -> LinearSystem {
        let n = self.mesh.num_cells();
        let mut matrix = SparseMatrix::new(n);
        let mut rhs = vec![0.0; n];

        let rho = self.fluid.density;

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

                // Distance approximation
                let d = if is_owner && neighbour_idx.is_some() {
                    let nb = neighbour_idx.unwrap();
                    let nb_cell = &self.mesh.cells[nb];
                    let dx = nb_cell.center[0] - cell.center[0];
                    let dy = nb_cell.center[1] - cell.center[1];
                    let dz = nb_cell.center[2] - cell.center[2];
                    (dx * dx + dy * dy + dz * dz).sqrt().max(1e-10)
                } else {
                    cell.volume.sqrt().max(1e-10)
                };

                // d coefficient from momentum: d_f = A_f / (a_P * d)
                let a_p_momentum = 1.0; // Placeholder: in full implementation, use actual a_P from momentum
                let d_f = area / (rho * a_p_momentum * d);

                if is_owner && neighbour_idx.is_some() {
                    let nb = neighbour_idx.unwrap();
                    matrix.add_entry(i, nb, -rho * d_f * area);
                    a_p += rho * d_f * area;
                } else if is_owner {
                    // Boundary face: no correction (p' = 0)
                    a_p += rho * d_f * area;
                }

                // Mass flux through face
                let u_f = if is_owner {
                    self.velocity.x.values[face.owner]
                } else if neighbour_idx.is_some() {
                    self.velocity.x.values[neighbour_idx.unwrap()]
                } else {
                    0.0
                };
                let v_f = if is_owner {
                    self.velocity.y.values[face.owner]
                } else if neighbour_idx.is_some() {
                    self.velocity.y.values[neighbour_idx.unwrap()]
                } else {
                    0.0
                };
                let w_f = if is_owner {
                    self.velocity.z.values[face.owner]
                } else if neighbour_idx.is_some() {
                    self.velocity.z.values[neighbour_idx.unwrap()]
                } else {
                    0.0
                };

                let flux = rho * (u_f * area_vector[0] + v_f * area_vector[1] + w_f * area_vector[2]);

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
        LinearSystem { matrix, rhs }
    }

    /// Correct the velocity field based on the pressure correction.
    ///
    /// The velocity correction is:
    ///
    /// ```text
    /// u'_P = -d_P (∇p')_P
    /// ```
    ///
    /// where `d_P = V / a_P` is the momentum equation coefficient inverse.
    fn correct_velocity(&mut self, p_prime: &[f64]) {
        let rho = self.fluid.density;

        for cell in &self.mesh.cells {
            let i = cell.index;
            let vol = cell.volume;

            // Approximate pressure correction gradient
            let grad_p_prime_x = self.approximate_scalar_gradient(p_prime, i, 0);
            let grad_p_prime_y = self.approximate_scalar_gradient(p_prime, i, 1);
            let grad_p_prime_z = self.approximate_scalar_gradient(p_prime, i, 2);

            // d_P = V / a_P (simplified: use volume-based approximation)
            let d_p = vol / rho.max(1e-30);

            self.velocity.x.values[i] -= d_p * grad_p_prime_x;
            self.velocity.y.values[i] -= d_p * grad_p_prime_y;
            self.velocity.z.values[i] -= d_p * grad_p_prime_z;
        }
    }

    /// Correct the pressure field.
    ///
    /// `p = p* + α_p * p'`
    fn correct_pressure(&mut self, p_prime: &[f64]) {
        let alpha_p = self.config.pressure_relaxation;

        for i in 0..self.pressure.values.len() {
            self.pressure.values[i] += alpha_p * p_prime[i];
        }
    }

    /// Compute residuals for all equations.
    ///
    /// The continuity residual is the mass imbalance summed over all cells.
    /// The momentum residuals are the L2-norms of the momentum equation residuals.
    fn compute_residuals(&self) -> Residuals {
        let n = self.mesh.num_cells();
        let rho = self.fluid.density;

        // Continuity residual: sum of mass imbalances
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

        // Momentum residuals (simplified: based on velocity magnitude)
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

    // -----------------------------------------------------------------------
    // Private helpers
    // -----------------------------------------------------------------------

    /// Solve a linear system using the configured solver.
    ///
    /// For symmetric systems (pressure), CG is preferred; for non-symmetric
    /// systems (momentum), BiCGSTAB is used.
    fn solve_linear_system(
        &self,
        system: &LinearSystem,
        initial_guess: &[f64],
        is_momentum: bool,
    ) -> Result<SolverResult, SolverError> {
        let config = if is_momentum {
            &self.config.momentum_solver_config
        } else {
            &self.config.pressure_solver_config
        };

        let result = if is_momentum {
            // Momentum equations are generally non-symmetric → BiCGSTAB
            bicgstab(&system.matrix, &system.rhs, initial_guess, config)
        } else {
            // Pressure correction equation is symmetric → CG
            conjugate_gradient(&system.matrix, &system.rhs, initial_guess, config)
        };

        Ok(result)
    }

    /// Approximate the pressure gradient at cell `i` for component `comp`.
    fn approximate_pressure_gradient(&self, i: usize, comp: usize) -> f64 {
        self.approximate_scalar_gradient(&self.pressure.values, i, comp)
    }

    /// Approximate the gradient of a scalar field at cell `i` for component `comp`.
    ///
    /// Uses a Green-Gauss cell-based approach: the gradient is computed from
    /// face-interpolated values weighted by face area vectors.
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

            // Face-interpolated value
            let phi_f = if is_owner && neighbour_idx.is_some() {
                0.5 * (phi[face.owner] + phi[neighbour_idx.unwrap()])
            } else if is_owner {
                phi[face.owner]
            } else if neighbour_idx.is_some() {
                phi[neighbour_idx.unwrap()]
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
// Parallel field operations
// ---------------------------------------------------------------------------

/// Compute residuals for all equations in parallel using Rayon.
///
/// This is the parallel version of [`SimpleSolver::compute_residuals`].
/// It parallelizes the face loop for continuity residuals and the cell
/// loop for momentum residuals using Rayon's `par_iter`.
///
/// # Arguments
///
/// * `velocity` — the velocity vector field at cell centers
/// * `mesh`     — the computational mesh
/// * `rho`      — fluid density
///
/// # Returns
///
/// A [`Residuals`] struct with parallelly-computed residuals.
///
/// # Author
///
/// Shiyuan
pub fn compute_residuals_parallel(
    velocity: &VectorField,
    mesh: &Mesh,
    rho: f64,
) -> Residuals {
    let n = mesh.num_cells();

    // Continuity residual: parallel sum of mass fluxes over faces
    let continuity_res: f64 = mesh
        .faces
        .par_iter()
        .map(|face| {
            let area_vector = face.area_vector;
            let owner = face.owner;

            let u_f = velocity.x.values[owner];
            let v_f = velocity.y.values[owner];
            let w_f = velocity.z.values[owner];

            rho * (u_f * area_vector[0] + v_f * area_vector[1] + w_f * area_vector[2])
        })
        .sum();

    let continuity_res = continuity_res.abs() / (rho * n as f64).max(1e-30);

    // Momentum residuals: parallel L2-norm of velocity components
    let (mom_x_sq, mom_y_sq, mom_z_sq): (f64, f64, f64) = (0..n)
        .into_par_iter()
        .map(|i| {
            let vx = velocity.x.values[i];
            let vy = velocity.y.values[i];
            let vz = velocity.z.values[i];
            (vx * vx, vy * vy, vz * vz)
        })
        .reduce(
            || (0.0, 0.0, 0.0),
            |(ax, ay, az), (bx, by, bz)| (ax + bx, ay + by, az + bz),
        );

    let scale = (n as f64).max(1.0).sqrt();

    Residuals {
        continuity: continuity_res,
        momentum_x: mom_x_sq.sqrt() / scale,
        momentum_y: mom_y_sq.sqrt() / scale,
        momentum_z: mom_z_sq.sqrt() / scale,
    }
}

/// Parallel field addition: `result[i] = a[i] + b[i]`.
///
/// Uses Rayon's `par_iter` for element-wise addition.
///
/// # Arguments
///
/// * `a` — First input field slice.
/// * `b` — Second input field slice.
///
/// # Returns
///
/// A new vector containing `a[i] + b[i]`.
///
/// # Author
///
/// Shiyuan
pub fn par_field_add(a: &[f64], b: &[f64]) -> Vec<f64> {
    let len = a.len().min(b.len());
    a[..len].par_iter().zip(&b[..len]).map(|(&ai, &bi)| ai + bi).collect()
}

/// Parallel field scaling: `result[i] = field[i] * factor`.
///
/// Uses Rayon's `par_iter` for element-wise scaling.
///
/// # Arguments
///
/// * `field` — Input field slice.
/// * `factor` — Scaling factor.
///
/// # Returns
///
/// A new vector containing `field[i] * factor`.
///
/// # Author
///
/// Shiyuan
pub fn par_field_scale(field: &[f64], factor: f64) -> Vec<f64> {
    field.par_iter().map(|&v| v * factor).collect()
}

/// Parallel field L2-norm: `sqrt(sum(field[i]^2))`.
///
/// Uses Rayon's `par_iter` for parallel reduction.
///
/// # Arguments
///
/// * `field` — Input field slice.
///
/// # Returns
///
/// The L2 norm of the field.
///
/// # Author
///
/// Shiyuan
pub fn par_field_norm(field: &[f64]) -> f64 {
    let sum_sq: f64 = field.par_iter().map(|&v| v * v).sum();
    sum_sq.sqrt()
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
        // Two cells sharing one internal face, plus two boundary faces.
        let nodes = vec![
            Node::new(0, [0.0, 0.0, 0.0]),
            Node::new(1, [1.0, 0.0, 0.0]),
            Node::new(2, [2.0, 0.0, 0.0]),
            Node::new(3, [0.0, 1.0, 0.0]),
            Node::new(4, [1.0, 1.0, 0.0]),
            Node::new(5, [2.0, 1.0, 0.0]),
        ];

        let faces = vec![
            // Internal face between cell 0 and cell 1
            Face::new(0, 0, Some(1), [1.0, 0.0, 0.0], [1.0, 0.5, 0.0], vec![1, 4]),
            // Boundary face on left of cell 0
            Face::new(1, 0, None, [-1.0, 0.0, 0.0], [0.0, 0.5, 0.0], vec![0, 3]),
            // Boundary face on right of cell 1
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
    fn test_simple_solver_creation() {
        let config = SimpleConfig::default();
        let mesh = make_test_mesh();
        let fluid = Fluid::water();

        let solver = SimpleSolver::new(config, mesh, fluid);
        assert_eq!(solver.velocity.len(), 2);
        assert_eq!(solver.pressure.len(), 2);
    }

    #[test]
    fn test_simple_config_default() {
        let config = SimpleConfig::default();
        assert!((config.pressure_relaxation - 0.3).abs() < 1e-10);
        assert!((config.momentum_relaxation - 0.7).abs() < 1e-10);
        assert_eq!(config.max_outer_iterations, 1000);
    }

    #[test]
    fn test_residuals_max() {
        let res = Residuals {
            continuity: 0.01,
            momentum_x: 0.05,
            momentum_y: 0.003,
            momentum_z: 0.001,
        };
        assert!((res.max() - 0.05).abs() < 1e-10);
    }

    #[test]
    fn test_solver_error_display() {
        let err = SolverError::MomentumNotConverged {
            iterations: 100,
            residual: 1e-3,
        };
        let msg = format!("{err}");
        assert!(msg.contains("momentum solver did not converge"));
        assert!(msg.contains("100"));
    }

    #[test]
    fn test_correct_pressure() {
        let config = SimpleConfig {
            pressure_relaxation: 0.3,
            ..SimpleConfig::default()
        };
        let mesh = make_test_mesh();
        let fluid = Fluid::water();

        let mut solver = SimpleSolver::new(config, mesh, fluid);
        solver.pressure.values = vec![1.0, 2.0];

        let p_prime = vec![0.5, -0.5];
        solver.correct_pressure(&p_prime);

        assert!((solver.pressure.values[0] - 1.15).abs() < 1e-10);
        assert!((solver.pressure.values[1] - 1.85).abs() < 1e-10);
    }

    #[test]
    fn test_compute_residuals_zero_velocity() {
        let config = SimpleConfig::default();
        let mesh = make_test_mesh();
        let fluid = Fluid::water();

        let solver = SimpleSolver::new(config, mesh, fluid);
        let res = solver.compute_residuals();

        assert!(res.continuity < 1e-10);
        assert!(res.momentum_x < 1e-10);
        assert!(res.momentum_y < 1e-10);
        assert!(res.momentum_z < 1e-10);
    }

    #[test]
    fn test_assemble_momentum() {
        let config = SimpleConfig::default();
        let mesh = make_test_mesh();
        let fluid = Fluid::water();

        let solver = SimpleSolver::new(config, mesh, fluid);

        // Assemble x-momentum
        let system = solver.assemble_momentum(0);
        assert_eq!(system.matrix.n, 2);
        assert_eq!(system.rhs.len(), 2);
    }

    #[test]
    fn test_assemble_pressure_correction() {
        let config = SimpleConfig::default();
        let mesh = make_test_mesh();
        let fluid = Fluid::water();

        let solver = SimpleSolver::new(config, mesh, fluid);

        let system = solver.assemble_pressure_correction();
        assert_eq!(system.matrix.n, 2);
        assert_eq!(system.rhs.len(), 2);
    }

    #[test]
    fn test_compute_residuals_parallel_zero_velocity() {
        let mesh = make_test_mesh();
        let velocity = VectorField::zeros("U", mesh.num_cells(), mesh.num_boundary_faces());
        let rho = 1000.0;

        let res = compute_residuals_parallel(&velocity, &mesh, rho);

        assert!(res.continuity < 1e-10);
        assert!(res.momentum_x < 1e-10);
        assert!(res.momentum_y < 1e-10);
        assert!(res.momentum_z < 1e-10);
    }

    #[test]
    fn test_compute_residuals_parallel_matches_sequential() {
        let config = SimpleConfig::default();
        let mesh = make_test_mesh();
        let fluid = Fluid::water();

        let solver = SimpleSolver::new(config, mesh, fluid);
        let seq_res = solver.compute_residuals();
        let par_res = compute_residuals_parallel(&solver.velocity, &solver.mesh, solver.fluid.density);

        assert!(
            (seq_res.continuity - par_res.continuity).abs() < 1e-12,
            "continuity mismatch: seq = {}, par = {}",
            seq_res.continuity,
            par_res.continuity
        );
        assert!(
            (seq_res.momentum_x - par_res.momentum_x).abs() < 1e-12,
            "momentum_x mismatch: seq = {}, par = {}",
            seq_res.momentum_x,
            par_res.momentum_x
        );
        assert!(
            (seq_res.momentum_y - par_res.momentum_y).abs() < 1e-12,
            "momentum_y mismatch: seq = {}, par = {}",
            seq_res.momentum_y,
            par_res.momentum_y
        );
        assert!(
            (seq_res.momentum_z - par_res.momentum_z).abs() < 1e-12,
            "momentum_z mismatch: seq = {}, par = {}",
            seq_res.momentum_z,
            par_res.momentum_z
        );
    }

    #[test]
    fn test_par_field_add() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        let result = par_field_add(&a, &b);
        assert_eq!(result, vec![5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_par_field_scale() {
        let field = vec![1.0, 2.0, 3.0];
        let result = par_field_scale(&field, 2.0);
        assert_eq!(result, vec![2.0, 4.0, 6.0]);
    }

    #[test]
    fn test_par_field_norm() {
        let field = vec![3.0, 4.0];
        let n = par_field_norm(&field);
        assert!((n - 5.0).abs() < 1e-10);
    }
}
