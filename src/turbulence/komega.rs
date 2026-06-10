//! k-ω SST (Shear Stress Transport) turbulence model for SyFluid CFD solver.
//!
//! The k-ω SST model by Menter (1994) combines the best aspects of the
//! k-ω model (near-wall accuracy) and the k-ε model (freestream independence)
//! through a blending function. It is widely regarded as the best general-purpose
//! two-equation RANS model for aerodynamic flows.
//!
//! # Transport Equations
//!
//! **k-equation:**
//! ∂(ρk)/∂t + ∂(ρuⱼk)/∂xⱼ = ∂/∂xⱼ[(μ + μ_t/σ_k) ∂k/∂xⱼ] + P̃_k - β* ρωk
//!
//! **ω-equation:**
//! ∂(ρω)/∂t + ∂(ρuⱼω)/∂xⱼ = ∂/∂xⱼ[(μ + μ_t/σ_ω) ∂ω/∂xⱼ]
//!   + α ρ (S²) - β ρω² + 2(1 - F₁) ρ(σ_ω₂/ω) (∂k/∂xⱼ)(∂ω/∂xⱼ)
//!
//! where F₁ is the blending function and the last term in the ω-equation is
//! the cross-diffusion term that activates in the k-ε region.
//!
//! # Eddy Viscosity
//!
//! μ_t = ρ a₁ k / max(a₁ ω, S F₂)
//!
//! where a₁ = 0.31 and F₂ is a second blending function. This formulation
//! ensures that the eddy viscosity is limited in adverse pressure gradient
//! regions, improving prediction of separation.
//!
//! # Blending Functions
//!
//! F₁ = tanh(arg₁⁴), where arg₁ depends on wall distance, k, ω, and y⁺
//! F₂ = tanh(arg₂²), where arg₂ depends on wall distance, k, and ω
//!
//! # References
//!
//! - Menter, F. R. (1994). "Two-Equation Eddy-Viscosity Turbulence Models for
//!   Engineering Applications." AIAA Journal, 32(8), 1598–1605.
//! - Menter, F. R., Kuntz, M., & Langtry, R. (2003). "Ten Years of Industrial
//!   Experience with the SST Turbulence Model." Turbulence, Heat and Mass
//!   Transfer 4, 625–632.
//!
//! Author: Shiyuan

use crate::mesh::Mesh;
use crate::discretization::{LinearSystem, ScalarField, VectorField, green_gauss_gradient};
use crate::material::Fluid;
use super::TurbulenceModel;
use super::velocity_magnitude;
use super::{compute_density_mass_flux, compute_strain_rate_field, harmonic_mean, build_boundary_index_map, add_convection_diffusion_face, add_boundary_convection, compute_diffusion_coeff};

#[cfg(test)]
use crate::mesh::Cell;

/// k-ω SST (Shear Stress Transport) turbulence model.
///
/// This model blends the k-ω formulation of Wilcox (near walls) with a
/// transformed k-ε formulation (away from walls) using the blending function
/// F₁. The eddy viscosity is limited to improve predictions of separated flows.
///
/// The model constants are interpolated between the k-ω set (subscript 1)
/// and the k-ε set (subscript 2) using F₁:
///
/// φ = F₁ φ₁ + (1 - F₁) φ₂
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct KOmegaSST {
    /// Turbulent kinetic energy field k [m²/s²]
    pub k: ScalarField,
    /// Specific dissipation rate field ω [1/s]
    pub omega: ScalarField,
    /// Distance from the nearest wall for each cell [m]
    pub wall_distance: Vec<f64>,

    // --- Model constants (k-ω set, subscript 1) ---
    /// α₁ constant for ω production (k-ω region)
    alpha_1: f64,
    /// β₁ constant for ω destruction (k-ω region)
    beta_1: f64,
    /// σ_k1: Turbulent Prandtl number for k diffusion (k-ω region)
    sigma_k1: f64,
    /// σ_ω1: Turbulent Prandtl number for ω diffusion (k-ω region)
    sigma_omega1: f64,

    // --- Model constants (k-ε set, subscript 2) ---
    /// α₂ constant for ω production (k-ε region)
    alpha_2: f64,
    /// β₂ constant for ω destruction (k-ε region)
    beta_2: f64,
    /// σ_k2: Turbulent Prandtl number for k diffusion (k-ε region)
    sigma_k2: f64,
    /// σ_ω2: Turbulent Prandtl number for ω diffusion (k-ε region)
    sigma_omega2: f64,

    // --- Common constants ---
    /// β* constant for k destruction
    beta_star: f64,
    /// α* constant (low-Re modification, = 1 for high-Re)
    alpha_star: f64,
    /// a₁ constant for eddy viscosity limitation
    a1: f64,
    /// Von Kármán constant
    kappa: f64,
}

impl KOmegaSST {
    /// Create a new k-ω SST model with field storage for `n_cells` cells
    /// and `n_boundary_faces` boundary faces.
    pub fn new(n_cells: usize, n_boundary_faces: usize) -> Self {
        Self {
            k: ScalarField::zeros("k", n_cells, n_boundary_faces),
            omega: ScalarField::zeros("omega", n_cells, n_boundary_faces),
            wall_distance: vec![0.001; n_cells],

            // k-ω constants (inner region)
            alpha_1: 0.5555556,  // 5/9
            beta_1: 0.075,
            sigma_k1: 0.85,
            sigma_omega1: 0.5,

            // k-ε constants (outer region)
            alpha_2: 0.4403548,
            beta_2: 0.0828,
            sigma_k2: 1.0,
            sigma_omega2: 0.856,

            // Common constants
            beta_star: 0.09,
            alpha_star: 1.0,
            a1: 0.31,
            kappa: 0.41,
        }
    }

    /// Compute the blending function F₁ at a cell.
    ///
    /// F₁ = tanh(arg₁⁴), where:
    /// arg₁ = min(max(√k/(β*ωy), 500ν/(y²ω)), 4σω₂k/(CD_kω y²))
    ///
    /// F₁ → 1 near walls (k-ω region)
    /// F₁ → 0 away from walls (k-ε region)
    fn blending_f1(&self, cell_index: usize, nu: f64, _mesh: &Mesh) -> f64 {
        let k = self.k.values[cell_index];
        let omega = self.omega.values[cell_index];
        let y = self.wall_distance[cell_index];

        if y < 1e-15 || omega < 1e-20 {
            return 1.0;
        }

        // Compute a preliminary F1 using a simplified CD_kω for the blending itself
        // to avoid circular dependency (cross_diffusion needs F1)
        let arg1a = (k.sqrt() / (self.beta_star * omega * y)).max(0.0);
        let arg1b = 500.0 * nu / (y * y * omega);
        // Use a simplified CD_kω estimate for the blending function
        let cd_estimate = 2.0 * self.sigma_omega2 * k / (y * y * omega + 1e-20);
        let arg1c = 4.0 * self.sigma_omega2 * k / (cd_estimate * y * y + 1e-20);

        let arg1 = arg1a.min(arg1b).max(arg1c);
        arg1.powi(4).tanh()
    }

    /// Compute the blending function F₂ at a cell.
    ///
    /// F₂ = tanh(arg₂²), where:
    /// arg₂ = max(2√k/(β*ωy), 500ν/(y²ω))
    fn blending_f2(&self, cell_index: usize, nu: f64) -> f64 {
        let k = self.k.values[cell_index];
        let omega = self.omega.values[cell_index];
        let y = self.wall_distance[cell_index];

        if y < 1e-15 || omega < 1e-20 {
            return 1.0;
        }

        let arg2a = 2.0 * k.sqrt() / (self.beta_star * omega * y);
        let arg2b = 500.0 * nu / (y * y * omega);
        let arg2 = arg2a.max(arg2b);
        (arg2 * arg2).tanh()
    }

    /// Compute the cross-diffusion term CD_kω at a cell.
    ///
    /// CD_kω = max(2σω₂(1 - F₁)(∂k/∂xⱼ)(∂ω/∂xⱼ) / ω, 10⁻²⁰)
    ///
    /// Requires the gradients of k and ω, computed via Green-Gauss.
    fn cross_diffusion(&self, cell_index: usize, mesh: &Mesh, f1: f64) -> f64 {
        let omega = self.omega.values[cell_index];
        if omega < 1e-20 {
            return 1e-20;
        }

        let grad_k = green_gauss_gradient(&self.k, mesh);
        let grad_omega = green_gauss_gradient(&self.omega, mesh);

        let gk = &grad_k[cell_index];
        let go = &grad_omega[cell_index];

        let dot_product = gk[0] * go[0] + gk[1] * go[1] + gk[2] * go[2];
        let cd = 2.0 * self.sigma_omega2 * (1.0 - f1) * dot_product / omega;
        cd.max(1e-20)
    }

    /// Compute the eddy viscosity μ_t at a cell.
    ///
    /// μ_t = ρ a₁ k / max(a₁ ω, S F₂)
    fn eddy_viscosity(&self, cell_index: usize, density: f64, nu: f64, strain_rate: f64) -> f64 {
        let k = self.k.values[cell_index];
        let omega = self.omega.values[cell_index];
        let f2 = self.blending_f2(cell_index, nu);

        let denominator = (self.a1 * omega).max(strain_rate * f2);
        if denominator > 1e-20 {
            density * self.a1 * k / denominator
        } else {
            0.0
        }
    }
}

impl TurbulenceModel for KOmegaSST {
    fn name(&self) -> &str {
        "k-omega SST"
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

            // ω = ρ k / μ_t = k / (ν · viscosity_ratio)
            let nu_t = nu * viscosity_ratio;
            if nu_t > 1e-20 {
                self.omega.values[i] = self.k.values[i] / nu_t;
            } else {
                // Fallback: estimate from length scale
                let length_scale = 0.07 * vel_mag.max(1e-10);
                self.omega.values[i] = self.k.values[i].sqrt()
                    / (self.beta_star.powf(0.25) * length_scale);
            }

            // Enforce minimum values
            self.k.values[i] = self.k.values[i].max(1e-10);
            self.omega.values[i] = self.omega.values[i].max(1e-10);
        }

        // Wall distance placeholder
        for i in 0..n_cells {
            self.wall_distance[i] = 0.001;
        }
    }

    fn effective_viscosity(&self, cell_index: usize, laminar_viscosity: f64) -> f64 {
        let density = 1.225; // TODO: Use actual density field
        let nu = laminar_viscosity / density;
        // Use a nominal strain rate estimate for Phase 1
        let strain_rate = (self.k.values[cell_index]
            / (self.wall_distance[cell_index].powi(2) + 1e-20))
        .sqrt();
        let mu_t = self.eddy_viscosity(cell_index, density, nu, strain_rate);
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
        let nu = fluid.kinematic_viscosity();

        // Compute strain rate magnitude at each cell
        let strain_rate = compute_strain_rate_field(velocity, mesh);

        // Compute blending functions and eddy viscosity at each cell
        let mut f1 = vec![0.0; n];
        let mut mu_t = vec![0.0; n];
        for i in 0..n {
            f1[i] = self.blending_f1(i, nu, mesh);
            mu_t[i] = self.eddy_viscosity(i, rho, nu, strain_rate[i]);
        }

        // Compute blended constants at each cell
        // φ = F₁ φ₁ + (1 - F₁) φ₂
        let sigma_k: Vec<f64> = (0..n)
            .map(|i| f1[i] * self.sigma_k1 + (1.0 - f1[i]) * self.sigma_k2)
            .collect();
        let sigma_omega: Vec<f64> = (0..n)
            .map(|i| f1[i] * self.sigma_omega1 + (1.0 - f1[i]) * self.sigma_omega2)
            .collect();
        let alpha: Vec<f64> = (0..n)
            .map(|i| f1[i] * self.alpha_1 + (1.0 - f1[i]) * self.alpha_2)
            .collect();
        let beta: Vec<f64> = (0..n)
            .map(|i| f1[i] * self.beta_1 + (1.0 - f1[i]) * self.beta_2)
            .collect();

        // Compute face mass fluxes with density
        let mass_flux = compute_density_mass_flux(mesh, velocity, rho);

        // Build boundary index map
        let bnd_map = build_boundary_index_map(mesh);

        // Initialize linear systems for k and omega
        let mut k_sys = LinearSystem::new(n);
        let mut omega_sys = LinearSystem::new(n);

        // Process all faces: convection + diffusion
        for face in &mesh.faces {
            let f = mass_flux[face.index];

            if face.is_internal() {
                let owner = face.owner;
                let neighbor = face.neighbor.expect("internal face must have neighbor");

                // Effective diffusivities at face (harmonic mean of blended values)
                let gamma_k_f = harmonic_mean(
                    mu + mu_t[owner] / sigma_k[owner],
                    mu + mu_t[neighbor] / sigma_k[neighbor],
                );
                let gamma_omega_f = harmonic_mean(
                    mu + mu_t[owner] / sigma_omega[owner],
                    mu + mu_t[neighbor] / sigma_omega[neighbor],
                );

                let d_k = compute_diffusion_coeff(mesh, owner, neighbor, gamma_k_f);
                let d_omega = compute_diffusion_coeff(mesh, owner, neighbor, gamma_omega_f);

                add_convection_diffusion_face(&mut k_sys, owner, neighbor, f, d_k);
                add_convection_diffusion_face(&mut omega_sys, owner, neighbor, f, d_omega);
            } else {
                let owner = face.owner;
                let bidx = bnd_map[face.index];
                add_boundary_convection(&mut k_sys, owner, f, self.k.boundary_values[bidx]);
                add_boundary_convection(&mut omega_sys, owner, f, self.omega.boundary_values[bidx]);
            }
        }

        // Add source terms for each cell
        for i in 0..n {
            let vol = mesh.cells[i].volume;
            let k = self.k.values[i].max(1e-10);
            let omega = self.omega.values[i].max(1e-10);
            let s = strain_rate[i];

            // Production P_k = mu_t * S^2 (limited)
            let pk = mu_t[i] * s * s;
            let pk_limited = pk.min(10.0 * rho * self.beta_star * k * omega);

            // k equation source:
            //   S_U = P_k (production, explicit)
            //   S_P = -β* ρ ω (destruction, implicit)
            let sp_k = -rho * self.beta_star * omega;
            k_sys.matrix.add_entry(i, i, -sp_k * vol);
            k_sys.rhs[i] += pk_limited * vol;

            // omega equation source:
            //   Production: α ρ S² (explicit)
            //   Destruction: -β ρ ω² (implicit: S_P = -β ρ ω)
            //   Cross-diffusion: (1 - F₁) · 2 σ_ω₂ ρ (∇k · ∇ω) / ω (explicit)
            let sp_omega = -rho * beta[i] * omega;
            let su_omega_prod = alpha[i] * rho * s * s;

            // Cross-diffusion term
            let cd = self.cross_diffusion(i, mesh, f1[i]);
            let su_omega_cd = (1.0 - f1[i]) * cd;

            omega_sys.matrix.add_entry(i, i, -sp_omega * vol);
            omega_sys.rhs[i] += (su_omega_prod + su_omega_cd) * vol;
        }

        k_sys.finalize();
        omega_sys.finalize();

        vec![k_sys, omega_sys]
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

        // Update ω from the second solution vector
        for (i, val) in solutions[1].iter().enumerate() {
            if i < self.omega.values.len() {
                self.omega.values[i] = val.max(1e-10);
            }
        }
    }

    fn momentum_source(&self, _cell_index: usize) -> [f64; 3] {
        // k-ω SST contributes to momentum only through effective viscosity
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
        // ε = β* · k · ω
        self.beta_star * self.k.values[cell_index] * self.omega.values[cell_index]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_komega_sst_name() {
        let model = KOmegaSST::new(10, 2);
        assert_eq!(model.name(), "k-omega SST");
    }

    #[test]
    fn test_komega_sst_two_equations() {
        let model = KOmegaSST::new(10, 2);
        assert_eq!(model.num_equations(), 2);
    }

    #[test]
    fn test_komega_sst_constants() {
        let model = KOmegaSST::new(10, 2);
        assert!((model.beta_star - 0.09).abs() < 1e-10);
        assert!((model.a1 - 0.31).abs() < 1e-10);
        assert!((model.beta_1 - 0.075).abs() < 1e-10);
        assert!((model.beta_2 - 0.0828).abs() < 1e-10);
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
    fn test_komega_sst_initialize() {
        let mut model = KOmegaSST::new(10, 2);
        let mesh = make_test_mesh_with_cells(10);
        let velocity = VectorField::zeros("U", 10, 2);
        let fluid = Fluid::air();

        model.initialize(&mesh, &velocity, &fluid, 0.05, 10.0);

        for val in &model.k.values {
            assert!(*val >= 1e-10);
        }
        for val in &model.omega.values {
            assert!(*val >= 1e-10);
        }
    }

    #[test]
    fn test_komega_sst_dissipation() {
        let model = KOmegaSST::new(1, 0);
        // ε = β* · k · ω
        let eps = model.turbulent_dissipation(0);
        // With default zero fields, ε = 0.09 * 0 * 0 = 0
        assert_eq!(eps, 0.0);
    }
}
