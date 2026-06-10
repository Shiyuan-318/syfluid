//! Spalart-Allmaras (SA) one-equation turbulence model.
//!
//! The SA model solves a single transport equation for the modified turbulent
//! kinematic viscosity ν̃ (nu-tilde), from which the eddy viscosity is computed.
//! It was specifically designed for aerodynamic wall-bounded flows and performs
//! well for boundary layers with adverse pressure gradients.
//!
//! # Transport Equation
//!
//! ∂(ρν̃)/∂t + ∂(ρuⱼν̃)/∂xⱼ =
//!   (1/σ) [ ∂/∂xⱼ((μ + ρν̃) ∂ν̃/∂xⱼ) + C_b2 ρ (∂ν̃/∂xⱼ)² ]
//!   + C_b1 S̃ ρν̃ (1 - f_t2)
//!   - C_w1 f_w ρ (ν̃/d)² f_t2
//!
//! # Model Constants
//!
//! | Constant | Value   |
//! |----------|---------|
//! | C_b1     | 0.1355  |
//! | C_b2     | 0.622   |
//! | σ        | 2/3     |
//! | C_w1     | C_b1/κ² + (1+C_b2)/σ |
//! | C_w2     | 0.3     |
//! | C_w3     | 2.0     |
//! | κ        | 0.41    |
//! | C_v1     | 7.1     |
//! | C_t1     | 1.0     |
//! | C_t2     | 2.0     |
//! | C_t3     | 1.1     |
//! | C_t4     | 2.0     |
//!
//! # References
//!
//! - Spalart, P. R., & Allmaras, S. R. (1992). "A One-Equation Turbulence
//!   Model for Aerodynamic Flows." AIAA Paper 92-0439.
//! - Spalart, P. R., & Allmaras, S. R. (1994). "A One-Equation Turbulence
//!   Model for Aerodynamic Flows." La Recherche Aérospatiale, 1, 5–21.
//!
//! Author: Shiyuan

use crate::mesh::Mesh;
use crate::discretization::{LinearSystem, ScalarField, VectorField, green_gauss_gradient};
use crate::material::Fluid;
use super::TurbulenceModel;
use super::velocity_magnitude;
use super::{compute_density_mass_flux, compute_strain_rate_field, harmonic_mean, build_boundary_index_map, add_convection_diffusion_face, add_boundary_convection, compute_diffusion_coeff};

/// Spalart-Allmaras one-equation turbulence model.
///
/// Solves a single transport equation for the modified turbulent viscosity
/// ν̃ (nu-tilde). The eddy viscosity is computed as:
///
/// μ_t = ρ ν̃ f_v1(ν̃/ν)
///
/// where f_v1 is a viscous damping function and ν is the kinematic viscosity.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SpalartAllmarasModel {
    /// Modified turbulent kinematic viscosity field ν̃ [m²/s]
    pub nu_tilde: ScalarField,

    /// Distance from the nearest wall for each cell [m]
    /// Required for the destruction term (ν̃/d)²
    pub wall_distance: Vec<f64>,

    // --- Model constants ---
    /// Production constant C_b1
    c_b1: f64,
    /// Destruction constant C_b2
    c_b2: f64,
    /// Turbulent Prandtl number σ
    sigma: f64,
    /// Destruction constant C_w1 = C_b1/κ² + (1 + C_b2)/σ
    c_w1: f64,
    /// Destruction constant C_w2
    c_w2: f64,
    /// Destruction constant C_w3
    c_w3: f64,
    /// Von Kármán constant κ
    kappa: f64,
    /// Viscous damping function constant C_v1
    c_v1: f64,
    /// Trip function constant C_t1
    c_t1: f64,
    /// Trip function constant C_t2
    c_t2: f64,
    /// Trip function constant C_t3
    c_t3: f64,
    /// Trip function constant C_t4
    c_t4: f64,
}

impl SpalartAllmarasModel {
    /// Create a new SA model with field storage for `n_cells` cells
    /// and `n_boundary_faces` boundary faces.
    ///
    /// Fields are initialized to zero; call `initialize()` to set
    /// physically meaningful freestream values.
    pub fn new(n_cells: usize, n_boundary_faces: usize) -> Self {
        let kappa = 0.41;
        let c_b1 = 0.1355;
        let c_b2 = 0.622;
        let sigma = 2.0 / 3.0;
        let c_w1 = c_b1 / (kappa * kappa) + (1.0 + c_b2) / sigma;

        Self {
            nu_tilde: ScalarField::zeros("nu_tilde", n_cells, n_boundary_faces),
            wall_distance: vec![0.0; n_cells],
            c_b1,
            c_b2,
            sigma,
            c_w1,
            c_w2: 0.3,
            c_w3: 2.0,
            kappa,
            c_v1: 7.1,
            c_t1: 1.0,
            c_t2: 2.0,
            c_t3: 1.1,
            c_t4: 2.0,
        }
    }

    /// Compute the viscous damping function f_v1.
    ///
    /// f_v1 = χ³ / (χ³ + C_v1³), where χ = ν̃/ν
    fn f_v1(&self, cell_index: usize, nu: f64) -> f64 {
        if nu <= 0.0 {
            return 1.0;
        }
        let chi = self.nu_tilde.values[cell_index] / nu;
        let chi_cubed = chi * chi * chi;
        let c_v1_cubed = self.c_v1 * self.c_v1 * self.c_v1;
        chi_cubed / (chi_cubed + c_v1_cubed)
    }

    /// Compute the damping function f_v2.
    ///
    /// f_v2 = 1 - χ / (1 + χ · f_v1)
    fn f_v2(&self, cell_index: usize, nu: f64) -> f64 {
        if nu <= 0.0 {
            return 0.0;
        }
        let chi = self.nu_tilde.values[cell_index] / nu;
        let fv1 = self.f_v1(cell_index, nu);
        1.0 - chi / (1.0 + chi * fv1)
    }

    /// Compute the modified vorticity S̃.
    ///
    /// S̃ = S + (ν̃ / (κ² d²)) · f_v2
    ///
    /// where S is the strain rate magnitude.
    fn s_tilde(&self, cell_index: usize, strain_rate: f64, nu: f64) -> f64 {
        let d = self.wall_distance[cell_index];
        if d < 1e-15 {
            return strain_rate;
        }
        let nu_t = self.nu_tilde.values[cell_index];
        let fv2 = self.f_v2(cell_index, nu);
        strain_rate + nu_t * fv2 / (self.kappa * self.kappa * d * d)
    }

    /// Compute the function f_w.
    ///
    /// f_w = g · ((1 + C_w3⁶) / (g⁶ + C_w3⁶))^(1/6)
    ///
    /// where g = r + C_w2 · (r⁵ - r) and r = ν̃ / (S̃ · κ² · d²)
    fn f_w(&self, cell_index: usize, strain_rate: f64, nu: f64) -> f64 {
        let d = self.wall_distance[cell_index];
        if d < 1e-15 {
            return 0.0;
        }
        let s_t = self.s_tilde(cell_index, strain_rate, nu);
        let nu_t = self.nu_tilde.values[cell_index];
        let r = if s_t * self.kappa * self.kappa * d * d > 1e-20 {
            nu_t / (s_t * self.kappa * self.kappa * d * d)
        } else {
            0.0
        };
        let r = r.max(0.0); // r must be non-negative
        let g = r + self.c_w2 * (r.powi(5) - r);
        let g6 = g.powi(6);
        let cw3_6 = self.c_w3.powi(6);
        g * ((1.0 + cw3_6) / (g6 + cw3_6)).powf(1.0 / 6.0)
    }

    /// Compute the turbulent eddy viscosity μ_t at a cell.
    ///
    /// μ_t = ρ · ν̃ · f_v1
    fn eddy_viscosity(&self, cell_index: usize, nu: f64, density: f64) -> f64 {
        let f_v1 = self.f_v1(cell_index, nu);
        density * self.nu_tilde.values[cell_index] * f_v1
    }
}

impl TurbulenceModel for SpalartAllmarasModel {
    fn name(&self) -> &str {
        "Spalart-Allmaras"
    }

    fn num_equations(&self) -> usize {
        1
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

        // Estimate freestream ν̃ from turbulence intensity and viscosity ratio.
        // For SA: ν̃ ≈ μ_t / (ρ · f_v1)
        // In the freestream, f_v1 ≈ 1, so ν̃ ≈ ν · viscosity_ratio
        let nu_tilde_init = nu * viscosity_ratio;

        for i in 0..n_cells {
            // Use velocity magnitude to modulate initialization
            let vel_mag = velocity_magnitude(velocity, i);
            let local_intensity = if vel_mag > 1e-10 { intensity } else { 0.001 };
            let local_nu_tilde = nu_tilde_init * local_intensity / intensity.max(1e-10);
            self.nu_tilde.values[i] = local_nu_tilde;
        }

        // Wall distance initialization requires a separate distance computation.
        // For Phase 1, we set a placeholder value.
        // TODO: Implement proper wall distance computation via Eikonal equation.
        for i in 0..n_cells {
            self.wall_distance[i] = 0.001; // Placeholder: 1 mm
        }
    }

    fn effective_viscosity(&self, cell_index: usize, laminar_viscosity: f64) -> f64 {
        let density = 1.225; // TODO: Use actual density field
        let nu = laminar_viscosity / density;
        let mu_t = self.eddy_viscosity(cell_index, nu, density);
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

        // Compute face mass fluxes with density
        let mass_flux = compute_density_mass_flux(mesh, velocity, rho);

        // Build boundary index map
        let bnd_map = build_boundary_index_map(mesh);

        // Compute gradient of nu_tilde for cross-diffusion term
        let grad_nu_tilde = green_gauss_gradient(&self.nu_tilde, mesh);

        // Initialize linear system for nu_tilde
        let mut sys = LinearSystem::new(n);

        // Process all faces: convection + diffusion
        for face in &mesh.faces {
            let f = mass_flux[face.index];

            if face.is_internal() {
                let owner = face.owner;
                let neighbor = face.neighbor.expect("internal face must have neighbor");

                // Effective diffusivity: (μ + ρν̃) / σ
                let gamma_o = (mu + rho * self.nu_tilde.values[owner]) / self.sigma;
                let gamma_n = (mu + rho * self.nu_tilde.values[neighbor]) / self.sigma;
                let gamma_f = harmonic_mean(gamma_o, gamma_n);

                let d_coeff = compute_diffusion_coeff(mesh, owner, neighbor, gamma_f);

                add_convection_diffusion_face(&mut sys, owner, neighbor, f, d_coeff);
            } else {
                let owner = face.owner;
                let bidx = bnd_map[face.index];
                add_boundary_convection(&mut sys, owner, f, self.nu_tilde.boundary_values[bidx]);
            }
        }

        // Add source terms for each cell
        for i in 0..n {
            let vol = mesh.cells[i].volume;
            let nu_t = self.nu_tilde.values[i];
            let d = self.wall_distance[i];
            let s = strain_rate[i];

            // Compute modified vorticity and f_w
            let s_t = self.s_tilde(i, s, nu);
            let fw = self.f_w(i, s, nu);

            // Production: P = C_b1 * S̃ * ρ * ν̃ (treat explicitly)
            let production = self.c_b1 * s_t * rho * nu_t;

            // Destruction: D = C_w1 * f_w * ρ * (ν̃/d)² (treat implicitly)
            // Linearize: D ≈ C_w1 * f_w * ρ * ν̃_old / d² * ν̃
            // S_P = -C_w1 * f_w * ρ * ν̃_old / d²
            let sp_destruction = if d > 1e-15 {
                -self.c_w1 * fw * rho * nu_t / (d * d)
            } else {
                0.0
            };

            // Cross-diffusion: (1/σ) * C_b2 * ρ * |∇ν̃|² (treat explicitly)
            let g = &grad_nu_tilde[i];
            let grad_nu_tilde_sq = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            let cross_diff = (1.0 / self.sigma) * self.c_b2 * rho * grad_nu_tilde_sq;

            // Add source contributions
            // A[P,P] -= S_P * V_P (destruction implicit)
            // rhs[P] += (production + cross_diff) * V_P
            sys.matrix.add_entry(i, i, -sp_destruction * vol);
            sys.rhs[i] += (production + cross_diff) * vol;
        }

        sys.finalize();

        vec![sys]
    }

    fn update_fields(&mut self, solutions: &[Vec<f64>]) {
        if solutions.is_empty() {
            return;
        }
        // Update ν̃ from the first (and only) solution vector
        let nu_tilde_sol = &solutions[0];
        for (i, val) in nu_tilde_sol.iter().enumerate() {
            if i < self.nu_tilde.values.len() {
                // Enforce non-negativity: ν̃ must be ≥ 0
                self.nu_tilde.values[i] = val.max(0.0);
            }
        }
    }

    fn momentum_source(&self, _cell_index: usize) -> [f64; 3] {
        // SA model contributes to momentum only through effective viscosity
        // in the diffusion term; explicit source is zero.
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

        // Estimate wall distance from cell centre to face centre
        let cell_center = mesh.cells[owner].center;
        let dx = cell_center[0] - face.center[0];
        let dy = cell_center[1] - face.center[1];
        let dz = cell_center[2] - face.center[2];
        let y = (dx * dx + dy * dy + dz * dz).sqrt();

        if y < 1e-15 || nu < 1e-15 {
            return 0.0;
        }

        // Friction velocity: u_τ = sqrt(τ_w / ρ)
        let tau_w = fluid.dynamic_viscosity * vel_mag / y;
        let u_tau = (tau_w / fluid.density).sqrt();
        u_tau * y / nu
    }

    fn turbulent_kinetic_energy(&self, cell_index: usize) -> f64 {
        // SA does not directly transport k; estimate from ν̃ and wall distance.
        // k ≈ (ν̃ · |S|) / (C_μ) where C_μ ≈ 0.09
        let nu_tilde = self.nu_tilde.values[cell_index];
        let c_mu: f64 = 0.09;
        if c_mu > 0.0 && nu_tilde > 0.0 {
            let d = self.wall_distance[cell_index];
            if d > 1e-15 {
                let strain_rate = nu_tilde / (self.kappa * d * self.kappa * d);
                nu_tilde * strain_rate / c_mu
            } else {
                0.0
            }
        } else {
            0.0
        }
    }

    fn turbulent_dissipation(&self, cell_index: usize) -> f64 {
        // ε ≈ C_μ^(3/4) · k^(3/2) / L, where L ~ κ·d
        let k = self.turbulent_kinetic_energy(cell_index);
        let c_mu: f64 = 0.09;
        let d = self.wall_distance[cell_index];
        if k > 0.0 && d > 1e-15 {
            let length_scale = self.kappa * d;
            c_mu.powf(0.75) * k.powf(1.5) / length_scale
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sa_model_name() {
        let model = SpalartAllmarasModel::new(10, 2);
        assert_eq!(model.name(), "Spalart-Allmaras");
    }

    #[test]
    fn test_sa_model_one_equation() {
        let model = SpalartAllmarasModel::new(10, 2);
        assert_eq!(model.num_equations(), 1);
    }

    #[test]
    fn test_sa_model_constants() {
        let model = SpalartAllmarasModel::new(10, 2);
        assert!((model.c_b1 - 0.1355).abs() < 1e-10);
        assert!((model.c_b2 - 0.622).abs() < 1e-10);
        assert!((model.sigma - 2.0 / 3.0).abs() < 1e-10);
        assert!((model.kappa - 0.41).abs() < 1e-10);
    }

    #[test]
    fn test_sa_f_v1() {
        let model = SpalartAllmarasModel::new(1, 0);
        // When nu = 0, f_v1 should return 1.0
        assert_eq!(model.f_v1(0, 0.0), 1.0);
    }

    #[test]
    fn test_sa_initialize() {
        let mut model = SpalartAllmarasModel::new(10, 2);
        let mesh = Mesh::new(3);
        let velocity = VectorField::zeros("U", 10, 2);
        let fluid = Fluid::air();

        model.initialize(&mesh, &velocity, &fluid, 0.05, 10.0);

        // After initialization, nu_tilde should be non-negative
        for val in &model.nu_tilde.values {
            assert!(*val >= 0.0);
        }
    }
}
