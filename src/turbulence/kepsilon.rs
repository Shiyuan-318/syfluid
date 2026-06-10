//! k-ε turbulence model family for SyFluid CFD solver.
//!
//! The k-ε models are two-equation RANS models that solve transport equations
//! for the turbulent kinetic energy k and its dissipation rate ε. They are
//! among the most widely used turbulence models in industrial CFD due to their
//! robustness and reasonable accuracy for a wide range of flows.
//!
//! # Transport Equations (General Form)
//!
//! **k-equation:**
//! ∂(ρk)/∂t + ∂(ρuⱼk)/∂xⱼ = ∂/∂xⱼ[(μ + μ_t/σ_k) ∂k/∂xⱼ] + P_k - ρε
//!
//! **ε-equation:**
//! ∂(ρε)/∂t + ∂(ρuⱼε)/∂xⱼ = ∂/∂xⱼ[(μ + μ_t/σ_ε) ∂ε/∂xⱼ] + C_ε1 (ε/k) P_k - C_ε2 ρ(ε²/k)
//!
//! where P_k is the production of turbulent kinetic energy due to mean strain.
//!
//! # Model Variants
//!
//! - **Standard k-ε** (Launder & Sharma, 1974): The original model, suitable for
//!   free shear flows but less accurate near walls and with adverse pressure gradients.
//! - **RNG k-ε** (Yakhot & Orszag, 1986): Modified ε-equation with an extra term
//!   that improves accuracy for rapidly strained and swirling flows.
//! - **Realizable k-ε** (Shih et al., 1995): Ensures realizability by making C_μ
//!   variable and modifying the ε-equation source terms.
//!
//! # References
//!
//! - Launder, B. E., & Sharma, B. I. (1974). "Application of the Energy-Dissipation
//!   Model of Turbulence to the Calculation of Flow Near a Spinning Disc."
//!   Letters in Heat and Mass Transfer, 1(2), 131–138.
//! - Yakhot, V., & Orszag, S. A. (1986). "Renormalization Group Analysis of
//!   Turbulence. I. Basic Theory." Journal of Scientific Computing, 1(1), 3–51.
//! - Shih, T.-H., Liou, W. W., Shabbir, A., Yang, Z., & Zhu, J. (1995).
//!   "A New k-ε Eddy Viscosity Model for High Reynolds Number Turbulent Flows."
//!   Computers & Fluids, 24(3), 227–238.
//!
//! Author: Shiyuan

use crate::mesh::Mesh;
use crate::discretization::{LinearSystem, ScalarField, VectorField};
use crate::material::Fluid;
use super::TurbulenceModel;
use super::velocity_magnitude;
use super::{compute_density_mass_flux, compute_strain_rate_field, harmonic_mean, build_boundary_index_map, add_convection_diffusion_face, add_boundary_convection, compute_diffusion_coeff};

#[cfg(test)]
use crate::mesh::Cell;

/// Square root of 2, used in Realizable k-ε model.
const fn sqrt2() -> f64 {
    1.4142135623730951
}

// ---------------------------------------------------------------------------
// Standard k-ε model
// ---------------------------------------------------------------------------

/// Standard k-ε turbulence model (Launder & Sharma, 1974).
///
/// The most widely used two-equation model. It computes the eddy viscosity as:
///
/// μ_t = ρ C_μ k² / ε
///
/// where C_μ = 0.09 is a constant. The model is robust and converges well but
/// has known deficiencies for:
/// - Wall-bounded flows (requires wall functions or low-Re modifications)
/// - Flows with strong adverse pressure gradients
/// - Separated and recirculating flows
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct StandardKEpsilon {
    /// Turbulent kinetic energy field k [m²/s²]
    pub k: ScalarField,
    /// Turbulent dissipation rate field ε [m²/s³]
    pub epsilon: ScalarField,
    /// Distance from the nearest wall for each cell [m]
    pub wall_distance: Vec<f64>,

    // --- Model constants ---
    /// C_μ constant for eddy viscosity computation
    c_mu: f64,
    /// C_ε1 constant for ε production term
    c_epsilon1: f64,
    /// C_ε2 constant for ε destruction term
    c_epsilon2: f64,
    /// Turbulent Prandtl number for k diffusion
    sigma_k: f64,
    /// Turbulent Prandtl number for ε diffusion
    sigma_epsilon: f64,
    /// Von Kármán constant
    kappa: f64,
}

impl StandardKEpsilon {
    /// Create a new Standard k-ε model with field storage for `n_cells` cells
    /// and `n_boundary_faces` boundary faces.
    pub fn new(n_cells: usize, n_boundary_faces: usize) -> Self {
        Self {
            k: ScalarField::zeros("k", n_cells, n_boundary_faces),
            epsilon: ScalarField::zeros("epsilon", n_cells, n_boundary_faces),
            wall_distance: vec![0.001; n_cells],
            c_mu: 0.09,
            c_epsilon1: 1.44,
            c_epsilon2: 1.92,
            sigma_k: 1.0,
            sigma_epsilon: 1.3,
            kappa: 0.4187,
        }
    }

    /// Compute the eddy viscosity μ_t at a cell.
    ///
    /// μ_t = ρ C_μ k² / ε
    fn eddy_viscosity(&self, cell_index: usize, density: f64) -> f64 {
        let k = self.k.values[cell_index];
        let eps = self.epsilon.values[cell_index];
        if eps > 1e-20 {
            density * self.c_mu * k * k / eps
        } else {
            0.0
        }
    }
}

impl TurbulenceModel for StandardKEpsilon {
    fn name(&self) -> &str {
        "Standard k-epsilon"
    }

    fn num_equations(&self) -> usize {
        2
    }

    fn initialize(
        &mut self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
        intensity: f64,
        viscosity_ratio: f64,
    ) {
        let nu = fluid.kinematic_viscosity();
        let n_cells = mesh.num_cells();

        for i in 0..n_cells {
            let vel_mag = velocity_magnitude(velocity, i);
            let local_intensity = if vel_mag > 1e-10 { intensity } else { 0.001 };

            // k = 1.5 · (I · U)²
            self.k.values[i] = 1.5 * (local_intensity * vel_mag).powi(2);

            // ε = ρ C_μ k² / μ_t
            let mu_t = fluid.dynamic_viscosity * viscosity_ratio;
            if mu_t > 1e-20 {
                self.epsilon.values[i] = fluid.density * self.c_mu
                    * self.k.values[i].powi(2) / mu_t;
            } else {
                // Fallback: estimate from length scale
                let length_scale = 0.07 * (vel_mag * nu / self.k.values[i].max(1e-20)).sqrt();
                self.epsilon.values[i] = self.c_mu.powf(0.75)
                    * self.k.values[i].powf(1.5) / length_scale.max(1e-10);
            }

            // Enforce minimum values
            self.k.values[i] = self.k.values[i].max(1e-10);
            self.epsilon.values[i] = self.epsilon.values[i].max(1e-10);
        }
    }

    fn effective_viscosity(&self, cell_index: usize, laminar_viscosity: f64) -> f64 {
        let density = 1.225; // TODO: Use actual density field
        let mu_t = self.eddy_viscosity(cell_index, density);
        laminar_viscosity + mu_t
    }

    fn assemble_equations(
        &self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
    ) -> Vec<LinearSystem> {
        let n = mesh.num_cells();
        let rho = fluid.density;
        let mu = fluid.dynamic_viscosity;

        // Compute strain rate magnitude at each cell
        let strain_rate = compute_strain_rate_field(velocity, mesh);

        // Compute eddy viscosity at each cell
        let mu_t: Vec<f64> = (0..n).map(|i| self.eddy_viscosity(i, rho)).collect();

        // Compute face mass fluxes with density
        let mass_flux = compute_density_mass_flux(mesh, velocity, rho);

        // Build boundary index map
        let bnd_map = build_boundary_index_map(mesh);

        // Initialize linear systems for k and epsilon
        let mut k_sys = LinearSystem::new(n);
        let mut eps_sys = LinearSystem::new(n);

        // Process all faces: convection + diffusion
        for face in &mesh.faces {
            let f = mass_flux[face.index];

            if face.is_internal() {
                let owner = face.owner;
                let neighbor = face.neighbor.expect("internal face must have neighbor");

                // Effective diffusivities at face (harmonic mean)
                let gamma_k_o = mu + mu_t[owner] / self.sigma_k;
                let gamma_k_n = mu + mu_t[neighbor] / self.sigma_k;
                let gamma_k_f = harmonic_mean(gamma_k_o, gamma_k_n);

                let gamma_eps_o = mu + mu_t[owner] / self.sigma_epsilon;
                let gamma_eps_n = mu + mu_t[neighbor] / self.sigma_epsilon;
                let gamma_eps_f = harmonic_mean(gamma_eps_o, gamma_eps_n);

                // Diffusion coefficients
                let d_k = compute_diffusion_coeff(mesh, owner, neighbor, gamma_k_f);
                let d_eps = compute_diffusion_coeff(mesh, owner, neighbor, gamma_eps_f);

                // Add convection + diffusion contributions
                add_convection_diffusion_face(&mut k_sys, owner, neighbor, f, d_k);
                add_convection_diffusion_face(&mut eps_sys, owner, neighbor, f, d_eps);
            } else {
                // Boundary face: zero gradient BC (no diffusion), convection only
                let owner = face.owner;
                let bidx = bnd_map[face.index];

                add_boundary_convection(&mut k_sys, owner, f, self.k.boundary_values[bidx]);
                add_boundary_convection(&mut eps_sys, owner, f, self.epsilon.boundary_values[bidx]);
            }
        }

        // Add source terms for each cell
        for i in 0..n {
            let vol = mesh.cells[i].volume;
            let k = self.k.values[i].max(1e-10);
            let eps = self.epsilon.values[i].max(1e-10);
            let s = strain_rate[i];

            // Production P_k = mu_t * S^2 (limited to prevent unphysical growth)
            let pk = mu_t[i] * s * s;
            let pk_limited = pk.min(10.0 * rho * eps);

            // k equation source:
            //   S_U = P_k (production, explicit)
            //   S_P = -rho * eps / k (destruction, implicit)
            //   A[P,P] -= S_P * V_P  =>  adds rho*eps/k * V_P to diagonal
            //   rhs[P] += S_U * V_P
            let sp_k = -rho * eps / k;
            k_sys.matrix.add_entry(i, i, -sp_k * vol);
            k_sys.rhs[i] += pk_limited * vol;

            // epsilon equation source:
            //   S_U = C_ε1 * (ε/k) * P_k (production, explicit)
            //   S_P = -C_ε2 * rho * eps / k (destruction, implicit)
            let sp_eps = -self.c_epsilon2 * rho * eps / k;
            let su_eps = self.c_epsilon1 * (eps / k) * pk_limited;
            eps_sys.matrix.add_entry(i, i, -sp_eps * vol);
            eps_sys.rhs[i] += su_eps * vol;
        }

        k_sys.finalize();
        eps_sys.finalize();

        vec![k_sys, eps_sys]
    }

    fn update_fields(&mut self, solutions: &[Vec<f64>]) {
        if solutions.len() < 2 {
            return;
        }

        // Update k from the first solution vector
        for (i, val) in solutions[0].iter().enumerate() {
            if i < self.k.values.len() {
                self.k.values[i] = val.max(1e-10);
            }
        }

        // Update ε from the second solution vector
        for (i, val) in solutions[1].iter().enumerate() {
            if i < self.epsilon.values.len() {
                self.epsilon.values[i] = val.max(1e-10);
            }
        }
    }

    fn momentum_source(&self, _cell_index: usize) -> [f64; 3] {
        [0.0; 3]
    }

    fn y_plus(
        &self,
        face_index: usize,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
    ) -> f64 {
        if face_index >= mesh.num_faces() {
            return 0.0;
        }

        let face = &mesh.faces[face_index];
        let owner = face.owner;
        let vel_mag = velocity_magnitude(velocity, owner);
        let nu = fluid.kinematic_viscosity();

        let cell_center = mesh.cells[owner].center;
        let dx = cell_center[0] - face.center[0];
        let dy = cell_center[1] - face.center[1];
        let dz = cell_center[2] - face.center[2];
        let y = (dx * dx + dy * dy + dz * dz).sqrt();

        if y < 1e-15 || nu < 1e-15 {
            return 0.0;
        }

        let tau_w = fluid.dynamic_viscosity * vel_mag / y;
        let u_tau = (tau_w / fluid.density).sqrt();
        u_tau * y / nu
    }

    fn turbulent_kinetic_energy(&self, cell_index: usize) -> f64 {
        self.k.values[cell_index]
    }

    fn turbulent_dissipation(&self, cell_index: usize) -> f64 {
        self.epsilon.values[cell_index]
    }
}

// ---------------------------------------------------------------------------
// RNG k-ε model
// ---------------------------------------------------------------------------

/// RNG k-ε turbulence model (Yakhot & Orszag, 1986).
///
/// Based on Renormalization Group theory, this variant adds an extra term
/// R_ε to the ε-equation that improves accuracy for rapidly strained flows
/// and flows with streamline curvature. The eddy viscosity formula is the
/// same as the Standard model but with different constants and the R_ε term.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct RngKEpsilon {
    /// Turbulent kinetic energy field k [m²/s²]
    pub k: ScalarField,
    /// Turbulent dissipation rate field ε [m²/s³]
    pub epsilon: ScalarField,
    /// Distance from the nearest wall for each cell [m]
    pub wall_distance: Vec<f64>,

    // --- Model constants (RNG values) ---
    /// C_μ constant
    c_mu: f64,
    /// C_ε1 constant
    c_epsilon1: f64,
    /// C_ε2 constant (RNG value: 1.68, different from Standard's 1.92)
    c_epsilon2: f64,
    /// Turbulent Prandtl number for k diffusion (RNG value)
    sigma_k: f64,
    /// Turbulent Prandtl number for ε diffusion (RNG value)
    sigma_epsilon: f64,
    /// η_0 constant for the RNG extra term
    eta_0: f64,
    /// β constant for the RNG extra term
    beta_rng: f64,
    /// Von Kármán constant
    kappa: f64,
}

impl RngKEpsilon {
    /// Create a new RNG k-ε model with field storage for `n_cells` cells
    /// and `n_boundary_faces` boundary faces.
    pub fn new(n_cells: usize, n_boundary_faces: usize) -> Self {
        Self {
            k: ScalarField::zeros("k", n_cells, n_boundary_faces),
            epsilon: ScalarField::zeros("epsilon", n_cells, n_boundary_faces),
            wall_distance: vec![0.001; n_cells],
            c_mu: 0.0845,
            c_epsilon1: 1.42,
            c_epsilon2: 1.68,
            sigma_k: 0.7194,
            sigma_epsilon: 0.7194,
            eta_0: 4.38,
            beta_rng: 0.012,
            kappa: 0.4187,
        }
    }

    /// Compute the eddy viscosity μ_t at a cell.
    fn eddy_viscosity(&self, cell_index: usize, density: f64) -> f64 {
        let k = self.k.values[cell_index];
        let eps = self.epsilon.values[cell_index];
        if eps > 1e-20 {
            density * self.c_mu * k * k / eps
        } else {
            0.0
        }
    }
}

impl TurbulenceModel for RngKEpsilon {
    fn name(&self) -> &str {
        "RNG k-epsilon"
    }

    fn num_equations(&self) -> usize {
        2
    }

    fn initialize(
        &mut self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
        intensity: f64,
        viscosity_ratio: f64,
    ) {
        let nu = fluid.kinematic_viscosity();
        let n_cells = mesh.num_cells();

        for i in 0..n_cells {
            let vel_mag = velocity_magnitude(velocity, i);
            let local_intensity = if vel_mag > 1e-10 { intensity } else { 0.001 };

            self.k.values[i] = 1.5 * (local_intensity * vel_mag).powi(2);

            let mu_t = fluid.dynamic_viscosity * viscosity_ratio;
            if mu_t > 1e-20 {
                self.epsilon.values[i] =
                    fluid.density * self.c_mu * self.k.values[i].powi(2) / mu_t;
            } else {
                let length_scale = 0.07 * (vel_mag * nu / self.k.values[i].max(1e-20)).sqrt();
                self.epsilon.values[i] = self.c_mu.powf(0.75)
                    * self.k.values[i].powf(1.5) / length_scale.max(1e-10);
            }

            self.k.values[i] = self.k.values[i].max(1e-10);
            self.epsilon.values[i] = self.epsilon.values[i].max(1e-10);
        }
    }

    fn effective_viscosity(&self, cell_index: usize, laminar_viscosity: f64) -> f64 {
        let density = 1.225;
        let mu_t = self.eddy_viscosity(cell_index, density);
        laminar_viscosity + mu_t
    }

    fn assemble_equations(
        &self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
    ) -> Vec<LinearSystem> {
        let n = mesh.num_cells();
        let rho = fluid.density;
        let mu = fluid.dynamic_viscosity;

        let strain_rate = compute_strain_rate_field(velocity, mesh);
        let mu_t: Vec<f64> = (0..n).map(|i| self.eddy_viscosity(i, rho)).collect();
        let mass_flux = compute_density_mass_flux(mesh, velocity, rho);
        let bnd_map = build_boundary_index_map(mesh);

        let mut k_sys = LinearSystem::new(n);
        let mut eps_sys = LinearSystem::new(n);

        for face in &mesh.faces {
            let f = mass_flux[face.index];

            if face.is_internal() {
                let owner = face.owner;
                let neighbor = face.neighbor.expect("internal face must have neighbor");

                let gamma_k_f = harmonic_mean(
                    mu + mu_t[owner] / self.sigma_k,
                    mu + mu_t[neighbor] / self.sigma_k,
                );
                let gamma_eps_f = harmonic_mean(
                    mu + mu_t[owner] / self.sigma_epsilon,
                    mu + mu_t[neighbor] / self.sigma_epsilon,
                );

                let d_k = compute_diffusion_coeff(mesh, owner, neighbor, gamma_k_f);
                let d_eps = compute_diffusion_coeff(mesh, owner, neighbor, gamma_eps_f);

                add_convection_diffusion_face(&mut k_sys, owner, neighbor, f, d_k);
                add_convection_diffusion_face(&mut eps_sys, owner, neighbor, f, d_eps);
            } else {
                let owner = face.owner;
                let bidx = bnd_map[face.index];
                add_boundary_convection(&mut k_sys, owner, f, self.k.boundary_values[bidx]);
                add_boundary_convection(&mut eps_sys, owner, f, self.epsilon.boundary_values[bidx]);
            }
        }

        for i in 0..n {
            let vol = mesh.cells[i].volume;
            let k = self.k.values[i].max(1e-10);
            let eps = self.epsilon.values[i].max(1e-10);
            let s = strain_rate[i];

            let pk = mu_t[i] * s * s;
            let pk_limited = pk.min(10.0 * rho * eps);

            // k equation source
            let sp_k = -rho * eps / k;
            k_sys.matrix.add_entry(i, i, -sp_k * vol);
            k_sys.rhs[i] += pk_limited * vol;

            // RNG epsilon equation source with extra R_ε term
            // η = S * k / ε
            let eta = if eps > 1e-20 { s * k / eps } else { 0.0 };
            // R_ε = η * (1 - η/η_0) * ε² / (k * (1 + β*η))
            let r_eps = if (1.0 + self.beta_rng * eta).abs() > 1e-20 {
                eta * (1.0 - eta / self.eta_0) * eps * eps
                    / (k * (1.0 + self.beta_rng * eta))
            } else {
                0.0
            };

            let sp_eps = -self.c_epsilon2 * rho * eps / k;
            let su_eps = self.c_epsilon1 * (eps / k) * pk_limited - rho * r_eps;
            eps_sys.matrix.add_entry(i, i, -sp_eps * vol);
            eps_sys.rhs[i] += su_eps * vol;
        }

        k_sys.finalize();
        eps_sys.finalize();

        vec![k_sys, eps_sys]
    }

    fn update_fields(&mut self, solutions: &[Vec<f64>]) {
        if solutions.len() < 2 {
            return;
        }
        for (i, val) in solutions[0].iter().enumerate() {
            if i < self.k.values.len() {
                self.k.values[i] = val.max(1e-10);
            }
        }
        for (i, val) in solutions[1].iter().enumerate() {
            if i < self.epsilon.values.len() {
                self.epsilon.values[i] = val.max(1e-10);
            }
        }
    }

    fn momentum_source(&self, _cell_index: usize) -> [f64; 3] {
        [0.0; 3]
    }

    fn y_plus(
        &self,
        face_index: usize,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
    ) -> f64 {
        if face_index >= mesh.num_faces() {
            return 0.0;
        }
        let face = &mesh.faces[face_index];
        let owner = face.owner;
        let vel_mag = velocity_magnitude(velocity, owner);
        let nu = fluid.kinematic_viscosity();
        let cell_center = mesh.cells[owner].center;
        let dx = cell_center[0] - face.center[0];
        let dy = cell_center[1] - face.center[1];
        let dz = cell_center[2] - face.center[2];
        let y = (dx * dx + dy * dy + dz * dz).sqrt();
        if y < 1e-15 || nu < 1e-15 {
            return 0.0;
        }
        let tau_w = fluid.dynamic_viscosity * vel_mag / y;
        let u_tau = (tau_w / fluid.density).sqrt();
        u_tau * y / nu
    }

    fn turbulent_kinetic_energy(&self, cell_index: usize) -> f64 {
        self.k.values[cell_index]
    }

    fn turbulent_dissipation(&self, cell_index: usize) -> f64 {
        self.epsilon.values[cell_index]
    }
}

// ---------------------------------------------------------------------------
// Realizable k-ε model
// ---------------------------------------------------------------------------

/// Realizable k-ε turbulence model (Shih et al., 1995).
///
/// The "realizable" variant ensures that the normal Reynolds stresses are
/// physically realizable (non-negative) by making C_μ variable as a function
/// of the mean strain rate and rotation. It also uses a different source term
/// in the ε-equation derived from the exact equation for the mean vorticity.
///
/// Key differences from Standard k-ε:
/// - C_μ is a function of mean strain and rotation rates (not constant)
/// - The ε-equation source is based on vorticity rather than production
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct RealizableKEpsilon {
    /// Turbulent kinetic energy field k [m²/s²]
    pub k: ScalarField,
    /// Turbulent dissipation rate field ε [m²/s³]
    pub epsilon: ScalarField,
    /// Distance from the nearest wall for each cell [m]
    pub wall_distance: Vec<f64>,

    // --- Model constants ---
    /// A_0 constant for C_μ computation
    a_0: f64,
    /// C_2 constant for ε destruction term
    c_2: f64,
    /// Turbulent Prandtl number for k diffusion
    sigma_k: f64,
    /// Turbulent Prandtl number for ε diffusion
    sigma_epsilon: f64,
    /// Von Kármán constant
    kappa: f64,
}

impl RealizableKEpsilon {
    /// Create a new Realizable k-ε model with field storage for `n_cells` cells
    /// and `n_boundary_faces` boundary faces.
    pub fn new(n_cells: usize, n_boundary_faces: usize) -> Self {
        Self {
            k: ScalarField::zeros("k", n_cells, n_boundary_faces),
            epsilon: ScalarField::zeros("epsilon", n_cells, n_boundary_faces),
            wall_distance: vec![0.001; n_cells],
            a_0: 4.04,
            c_2: 1.9,
            sigma_k: 1.0,
            sigma_epsilon: 1.2,
            kappa: 0.4187,
        }
    }

    /// Compute the variable C_μ at a cell.
    ///
    /// C_μ = 1 / (A_0 + A_s · k · U* / ε)
    ///
    /// where U* = sqrt(2 S_ij S_ij + Ω_ij Ω_ij) and A_s depends on the
    /// strain rate tensor invariants.
    fn c_mu_variable(&self, cell_index: usize, strain_rate: f64) -> f64 {
        let k = self.k.values[cell_index];
        let eps = self.epsilon.values[cell_index];
        if eps < 1e-20 || k < 1e-20 {
            return 0.09;
        }
        let _eta = strain_rate * k / eps;
        let a_s = sqrt2(); // Simplified A_s ≈ √2
        let u_star = strain_rate; // U* ≈ |S| for incompressible flow
        1.0 / (self.a_0 + a_s * u_star * k / eps)
    }

    /// Compute the eddy viscosity μ_t at a cell.
    fn eddy_viscosity(&self, cell_index: usize, density: f64, strain_rate: f64) -> f64 {
        let k = self.k.values[cell_index];
        let eps = self.epsilon.values[cell_index];
        let c_mu = self.c_mu_variable(cell_index, strain_rate);
        if eps > 1e-20 {
            density * c_mu * k * k / eps
        } else {
            0.0
        }
    }
}

impl TurbulenceModel for RealizableKEpsilon {
    fn name(&self) -> &str {
        "Realizable k-epsilon"
    }

    fn num_equations(&self) -> usize {
        2
    }

    fn initialize(
        &mut self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
        intensity: f64,
        viscosity_ratio: f64,
    ) {
        let nu = fluid.kinematic_viscosity();
        let n_cells = mesh.num_cells();

        for i in 0..n_cells {
            let vel_mag = velocity_magnitude(velocity, i);
            let local_intensity = if vel_mag > 1e-10 { intensity } else { 0.001 };

            self.k.values[i] = 1.5 * (local_intensity * vel_mag).powi(2);

            let mu_t = fluid.dynamic_viscosity * viscosity_ratio;
            let c_mu = 0.09; // Use standard C_μ for initialization
            if mu_t > 1e-20 {
                self.epsilon.values[i] =
                    fluid.density * c_mu * self.k.values[i].powi(2) / mu_t;
            } else {
                let length_scale = 0.07 * (vel_mag * nu / self.k.values[i].max(1e-20)).sqrt();
                self.epsilon.values[i] = c_mu.powf(0.75)
                    * self.k.values[i].powf(1.5) / length_scale.max(1e-10);
            }

            self.k.values[i] = self.k.values[i].max(1e-10);
            self.epsilon.values[i] = self.epsilon.values[i].max(1e-10);
        }
    }

    fn effective_viscosity(&self, cell_index: usize, laminar_viscosity: f64) -> f64 {
        let density = 1.225;
        // Use a nominal strain rate estimate
        let strain_rate = (self.k.values[cell_index]
            / (self.wall_distance[cell_index].powi(2) + 1e-20))
        .sqrt();
        let mu_t = self.eddy_viscosity(cell_index, density, strain_rate);
        laminar_viscosity + mu_t
    }

    fn assemble_equations(
        &self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
    ) -> Vec<LinearSystem> {
        let n = mesh.num_cells();
        let rho = fluid.density;
        let mu = fluid.dynamic_viscosity;

        let strain_rate = compute_strain_rate_field(velocity, mesh);
        let mu_t: Vec<f64> = (0..n).map(|i| self.eddy_viscosity(i, rho, strain_rate[i])).collect();
        let mass_flux = compute_density_mass_flux(mesh, velocity, rho);
        let bnd_map = build_boundary_index_map(mesh);

        let mut k_sys = LinearSystem::new(n);
        let mut eps_sys = LinearSystem::new(n);

        for face in &mesh.faces {
            let f = mass_flux[face.index];

            if face.is_internal() {
                let owner = face.owner;
                let neighbor = face.neighbor.expect("internal face must have neighbor");

                let gamma_k_f = harmonic_mean(
                    mu + mu_t[owner] / self.sigma_k,
                    mu + mu_t[neighbor] / self.sigma_k,
                );
                let gamma_eps_f = harmonic_mean(
                    mu + mu_t[owner] / self.sigma_epsilon,
                    mu + mu_t[neighbor] / self.sigma_epsilon,
                );

                let d_k = compute_diffusion_coeff(mesh, owner, neighbor, gamma_k_f);
                let d_eps = compute_diffusion_coeff(mesh, owner, neighbor, gamma_eps_f);

                add_convection_diffusion_face(&mut k_sys, owner, neighbor, f, d_k);
                add_convection_diffusion_face(&mut eps_sys, owner, neighbor, f, d_eps);
            } else {
                let owner = face.owner;
                let bidx = bnd_map[face.index];
                add_boundary_convection(&mut k_sys, owner, f, self.k.boundary_values[bidx]);
                add_boundary_convection(&mut eps_sys, owner, f, self.epsilon.boundary_values[bidx]);
            }
        }

        for i in 0..n {
            let vol = mesh.cells[i].volume;
            let k = self.k.values[i].max(1e-10);
            let eps = self.epsilon.values[i].max(1e-10);
            let s = strain_rate[i];

            // Production P_k = mu_t * S^2 (limited)
            let pk = mu_t[i] * s * s;
            let pk_limited = pk.min(10.0 * rho * eps);

            // k equation source: same as standard k-epsilon
            let sp_k = -rho * eps / k;
            k_sys.matrix.add_entry(i, i, -sp_k * vol);
            k_sys.rhs[i] += pk_limited * vol;

            // Realizable epsilon equation source:
            // Production: C_1 * rho * S * eps (based on mean strain rate, not P_k)
            // Destruction: C_2 * rho * eps^2 / (k + sqrt(nu * eps))
            let c_1 = 1.44_f64.max(0.43 * s * k / eps);
            let denominator = k + (fluid.kinematic_viscosity() * eps).sqrt();
            let sp_eps = if denominator > 1e-20 {
                -self.c_2 * rho * eps / denominator
            } else {
                -self.c_2 * rho * eps / k
            };
            let su_eps = c_1 * rho * s * eps;
            eps_sys.matrix.add_entry(i, i, -sp_eps * vol);
            eps_sys.rhs[i] += su_eps * vol;
        }

        k_sys.finalize();
        eps_sys.finalize();

        vec![k_sys, eps_sys]
    }

    fn update_fields(&mut self, solutions: &[Vec<f64>]) {
        if solutions.len() < 2 {
            return;
        }
        for (i, val) in solutions[0].iter().enumerate() {
            if i < self.k.values.len() {
                self.k.values[i] = val.max(1e-10);
            }
        }
        for (i, val) in solutions[1].iter().enumerate() {
            if i < self.epsilon.values.len() {
                self.epsilon.values[i] = val.max(1e-10);
            }
        }
    }

    fn momentum_source(&self, _cell_index: usize) -> [f64; 3] {
        [0.0; 3]
    }

    fn y_plus(
        &self,
        face_index: usize,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
    ) -> f64 {
        if face_index >= mesh.num_faces() {
            return 0.0;
        }
        let face = &mesh.faces[face_index];
        let owner = face.owner;
        let vel_mag = velocity_magnitude(velocity, owner);
        let nu = fluid.kinematic_viscosity();
        let cell_center = mesh.cells[owner].center;
        let dx = cell_center[0] - face.center[0];
        let dy = cell_center[1] - face.center[1];
        let dz = cell_center[2] - face.center[2];
        let y = (dx * dx + dy * dy + dz * dz).sqrt();
        if y < 1e-15 || nu < 1e-15 {
            return 0.0;
        }
        let tau_w = fluid.dynamic_viscosity * vel_mag / y;
        let u_tau = (tau_w / fluid.density).sqrt();
        u_tau * y / nu
    }

    fn turbulent_kinetic_energy(&self, cell_index: usize) -> f64 {
        self.k.values[cell_index]
    }

    fn turbulent_dissipation(&self, cell_index: usize) -> f64 {
        self.epsilon.values[cell_index]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_standard_kepsilon_name() {
        let model = StandardKEpsilon::new(10, 2);
        assert_eq!(model.name(), "Standard k-epsilon");
    }

    #[test]
    fn test_standard_kepsilon_two_equations() {
        let model = StandardKEpsilon::new(10, 2);
        assert_eq!(model.num_equations(), 2);
    }

    #[test]
    fn test_standard_kepsilon_constants() {
        let model = StandardKEpsilon::new(10, 2);
        assert!((model.c_mu - 0.09).abs() < 1e-10);
        assert!((model.c_epsilon1 - 1.44).abs() < 1e-10);
        assert!((model.c_epsilon2 - 1.92).abs() < 1e-10);
    }

    #[test]
    fn test_rng_kepsilon_name() {
        let model = RngKEpsilon::new(10, 2);
        assert_eq!(model.name(), "RNG k-epsilon");
    }

    #[test]
    fn test_rng_kepsilon_constants() {
        let model = RngKEpsilon::new(10, 2);
        assert!((model.c_mu - 0.0845).abs() < 1e-10);
        assert!((model.c_epsilon2 - 1.68).abs() < 1e-10);
    }

    #[test]
    fn test_realizable_kepsilon_name() {
        let model = RealizableKEpsilon::new(10, 2);
        assert_eq!(model.name(), "Realizable k-epsilon");
    }

    fn make_test_mesh_with_cells(n_cells: usize) -> Mesh {
        let mut mesh = Mesh::new(3);
        for i in 0..n_cells {
            mesh.cells.push(Cell::new(
                i,
                [i as f64, 0.0, 0.0],
                1.0,
                vec![],
                vec![],
                vec![],
            ));
        }
        mesh
    }

    #[test]
    fn test_kepsilon_initialize() {
        let mut model = StandardKEpsilon::new(10, 2);
        let mesh = make_test_mesh_with_cells(10);
        let velocity = VectorField::zeros("U", 10, 2);
        let fluid = Fluid::air();

        model.initialize(&mesh, &velocity, &fluid, 0.05, 10.0);

        for val in &model.k.values {
            assert!(*val >= 1e-10);
        }
        for val in &model.epsilon.values {
            assert!(*val >= 1e-10);
        }
    }
}
