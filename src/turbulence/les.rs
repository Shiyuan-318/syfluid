//! Large Eddy Simulation (LES) sub-grid scale models for SyFluid CFD solver.
//!
//! LES resolves the large, energy-carrying turbulent eddies directly while
//! modeling the effect of the smaller, universal sub-grid scales. The sub-grid
//! scale (SGS) stress tensor is modeled using an eddy viscosity approach:
//!
//! τ_ij = -2 μ_sgs S_ij
//!
//! where μ_sgs is the sub-grid scale viscosity and S_ij is the resolved
//! strain rate tensor. Different SGS models differ in how μ_sgs is computed.
//!
//! # Supported Models
//!
//! - **Smagorinsky** (1963): The simplest and most widely used SGS model.
//!   μ_sgs = ρ (C_s Δ)² |S|, where C_s is the Smagorinsky constant
//!   and Δ is the filter width (grid spacing).
//!
//! - **WALE** (Nicoud & Ducros, 1999): Wall-Adapting Local Eddy-viscosity
//!   model. Returns the correct wall-asymptotic behavior (μ_sgs ∝ y³)
//!   without requiring dynamic procedure or wall damping functions.
//!
//! # References
//!
//! - Smagorinsky, J. (1963). "General Circulation Experiments with the
//!   Primitive Equations." Monthly Weather Review, 91(3), 99–164.
//! - Nicoud, F., & Ducros, F. (1999). "Subgrid-Scale Stress Modelling
//!   Based on the Square of the Velocity Gradient Tensor." Flow, Turbulence
//!   and Combustion, 62(3), 183–200.
//!
//! Author: Shiyuan

use crate::mesh::Mesh;
use crate::discretization::{LinearSystem, ScalarField, VectorField, green_gauss_gradient_vector};
use crate::material::Fluid;
use super::TurbulenceModel;
use super::velocity_magnitude;
use super::strain_rate_magnitude;

// ---------------------------------------------------------------------------
// Smagorinsky SGS model
// ---------------------------------------------------------------------------

/// Smagorinsky sub-grid scale model for LES.
///
/// The Smagorinsky model computes the SGS eddy viscosity as:
///
/// μ_sgs = ρ (C_s Δ)² |S|
///
/// where:
/// - C_s is the Smagorinsky constant (typically 0.1–0.2, default 0.17)
/// - Δ is the filter width, typically computed as Δ = (V_cell)^(1/3)
/// - |S| = √(2 S_ij S_ij) is the magnitude of the resolved strain rate tensor
///
/// # Limitations
///
/// - Over-dissipative near walls (requires van Driest damping or dynamic procedure)
/// - Does not allow backscatter (energy transfer from SGS to resolved scales)
/// - Constant C_s is not universal; optimal value varies by flow type
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SmagorinskyModel {
    /// Sub-grid scale viscosity field μ_sgs [Pa·s]
    pub mu_sgs: ScalarField,
    /// Filter width (grid spacing) for each cell [m]
    pub filter_width: Vec<f64>,
    /// Resolved strain rate magnitude for each cell [1/s]
    pub strain_rate: Vec<f64>,

    // --- Model constants ---
    /// Smagorinsky constant C_s
    c_s: f64,
    /// Von Kármán constant (for van Driest damping)
    kappa: f64,
}

impl SmagorinskyModel {
    /// Create a new Smagorinsky model with field storage for `n_cells` cells
    /// and `n_boundary_faces` boundary faces.
    pub fn new(n_cells: usize, n_boundary_faces: usize) -> Self {
        Self {
            mu_sgs: ScalarField::zeros("mu_sgs", n_cells, n_boundary_faces),
            filter_width: vec![0.0; n_cells],
            strain_rate: vec![0.0; n_cells],
            c_s: 0.17,
            kappa: 0.41,
        }
    }

    /// Compute the filter width from cell volume.
    ///
    /// Δ = (V_cell)^(1/3)
    fn compute_filter_width(cell_volume: f64) -> f64 {
        cell_volume.cbrt()
    }

    /// Compute the van Driest damping function for near-wall correction.
    ///
    /// f_d = 1 - exp(-y⁺ / A⁺), where A⁺ = 26
    #[allow(dead_code)]
    fn van_driest_damping(y_plus: f64) -> f64 {
        let a_plus = 26.0;
        1.0 - (-y_plus / a_plus).exp()
    }

    /// Compute the SGS viscosity from the resolved velocity field.
    ///
    /// This method should be called by the solver at each time step after
    /// the velocity field has been updated.
    ///
    /// μ_sgs = ρ (C_s Δ)² |S̄|
    ///
    /// where |S̄| = √(2 S̄_ij S̄_ij) is computed from the Green-Gauss
    /// velocity gradient tensor.
    pub fn compute_sgs_viscosity(
        &mut self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
    ) {
        let n_cells = mesh.num_cells();

        // Compute velocity gradient tensor using Green-Gauss
        let vel_grad = green_gauss_gradient_vector(velocity, mesh);

        for i in 0..n_cells {
            // Compute strain rate magnitude from velocity gradient tensor
            let strain_mag = strain_rate_magnitude(&vel_grad[i]);

            let delta = self.filter_width[i];
            let mu_sgs = fluid.density * (self.c_s * delta).powi(2) * strain_mag;

            self.mu_sgs.values[i] = mu_sgs;
            self.strain_rate[i] = strain_mag;
        }
    }
}

impl TurbulenceModel for SmagorinskyModel {
    fn name(&self) -> &str {
        "LES Smagorinsky"
    }

    fn num_equations(&self) -> usize {
        // Algebraic SGS model — no transport equations
        0
    }

    fn initialize(
        &mut self,
        mesh: &Mesh,
        _velocity: &VectorField,
        _fluid: &Fluid,
        _intensity: f64,
        _viscosity_ratio: f64,
    ) {
        let n_cells = mesh.num_cells();

        // Compute filter widths from cell volumes
        for i in 0..n_cells {
            self.filter_width[i] = Self::compute_filter_width(mesh.cells[i].volume);
        }

        // SGS viscosity starts at zero (will be computed from resolved field)
        self.mu_sgs = ScalarField::zeros("mu_sgs", n_cells, mesh.num_boundary_faces());
    }

    fn effective_viscosity(&self, cell_index: usize, laminar_viscosity: f64) -> f64 {
        laminar_viscosity + self.mu_sgs.values[cell_index]
    }

    fn assemble_equations(
        &self,
        _mesh: &Mesh,
        _velocity: &VectorField,
        _fluid: &Fluid,
    ) -> Vec<LinearSystem> {
        // No transport equations for algebraic SGS models
        Vec::new()
    }

    fn update_fields(&mut self, _solutions: &[Vec<f64>]) {
        // No transport equations to update for algebraic SGS models.
        // The SGS viscosity is updated directly from the resolved velocity
        // field via `compute_sgs_viscosity()` (to be called by the solver).
    }

    fn momentum_source(&self, _cell_index: usize) -> [f64; 3] {
        // LES SGS models contribute only through effective viscosity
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
        // k_sgs ≈ (μ_sgs / (ρ C_k Δ))², where C_k ≈ 0.094
        let c_k = 0.094;
        let delta = self.filter_width[cell_index];
        if delta > 1e-15 {
            let mu_sgs = self.mu_sgs.values[cell_index];
            let rho = 1.225; // TODO: use actual density
            (mu_sgs / (rho * c_k * delta)).powi(2)
        } else {
            0.0
        }
    }

    fn turbulent_dissipation(&self, cell_index: usize) -> f64 {
        // ε_sgs = C_ε k_sgs^(3/2) / Δ, where C_ε ≈ 0.610
        let k_sgs = self.turbulent_kinetic_energy(cell_index);
        let delta = self.filter_width[cell_index];
        let c_epsilon = 0.610;
        if k_sgs > 0.0 && delta > 1e-15 {
            c_epsilon * k_sgs.powf(1.5) / delta
        } else {
            0.0
        }
    }
}

// ---------------------------------------------------------------------------
// WALE SGS model
// ---------------------------------------------------------------------------

/// WALE (Wall-Adapting Local Eddy-viscosity) SGS model for LES.
///
/// The WALE model computes the SGS eddy viscosity as:
///
/// μ_sgs = ρ (C_w Δ)² (S^d_ij S^d_ij)^(3/2) / [(S_ij S_ij)^(5/2) + (S^d_ij S^d_ij)^(5/4)]
///
/// where S^d_ij is the traceless symmetric part of the square of the
/// velocity gradient tensor. Key advantages over Smagorinsky:
///
/// - Correct near-wall asymptotic behavior: μ_sgs ∝ y³ (without damping)
/// - Accounts for both strain and rotation rates
/// - Recovers zero eddy viscosity in pure shear (laminar) flow
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct WALEModel {
    /// Sub-grid scale viscosity field μ_sgs [Pa·s]
    pub mu_sgs: ScalarField,
    /// Filter width (grid spacing) for each cell [m]
    pub filter_width: Vec<f64>,

    // --- Model constants ---
    /// WALE constant C_w (typically 0.325–0.60, default 0.325)
    c_w: f64,
    /// Von Kármán constant
    kappa: f64,
}

impl WALEModel {
    /// Create a new WALE model with field storage for `n_cells` cells
    /// and `n_boundary_faces` boundary faces.
    pub fn new(n_cells: usize, n_boundary_faces: usize) -> Self {
        Self {
            mu_sgs: ScalarField::zeros("mu_sgs", n_cells, n_boundary_faces),
            filter_width: vec![0.0; n_cells],
            c_w: 0.325,
            kappa: 0.41,
        }
    }

    /// Compute the SGS viscosity from the resolved velocity field.
    ///
    /// μ_sgs = ρ (C_w Δ)² (S^d : S^d)^(3/2) / [(S̄ : S̄)^(5/2) + (S^d : S^d)^(5/4)]
    ///
    /// where S^d_ij is the traceless symmetric part of the square of the
    /// velocity gradient tensor:
    ///
    /// S^d_ij = 0.5 * (ḡ_ik ḡ_kj + ḡ_ki ḡ_jk) - (1/3) δ_ij ḡ_kl ḡ_lk
    ///
    /// and ḡ_ij = ∂ū_i/∂x_j is the resolved velocity gradient tensor.
    pub fn compute_sgs_viscosity(
        &mut self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
    ) {
        let n_cells = mesh.num_cells();

        // Compute velocity gradient tensor using Green-Gauss
        let vel_grad = green_gauss_gradient_vector(velocity, mesh);

        for i in 0..n_cells {
            let delta = self.filter_width[i];
            let g = vel_grad[i];

            // Compute S̄_ij = 0.5 * (∂u_i/∂x_j + ∂u_j/∂x_i)
            let s = [
                [0.5 * (g[0][0] + g[0][0]), 0.5 * (g[0][1] + g[1][0]), 0.5 * (g[0][2] + g[2][0])],
                [0.5 * (g[1][0] + g[0][1]), 0.5 * (g[1][1] + g[1][1]), 0.5 * (g[1][2] + g[2][1])],
                [0.5 * (g[2][0] + g[0][2]), 0.5 * (g[2][1] + g[1][2]), 0.5 * (g[2][2] + g[2][2])],
            ];

            // S̄ : S̄ = S̄_ij S̄_ij
            let s_sq = s[0][0]*s[0][0] + s[0][1]*s[0][1] + s[0][2]*s[0][2]
                     + s[1][0]*s[1][0] + s[1][1]*s[1][1] + s[1][2]*s[1][2]
                     + s[2][0]*s[2][0] + s[2][1]*s[2][1] + s[2][2]*s[2][2];

            // Compute g^2 = g_ik g_kj (matrix product)
            let g2 = [
                [g[0][0]*g[0][0] + g[0][1]*g[1][0] + g[0][2]*g[2][0],
                 g[0][0]*g[0][1] + g[0][1]*g[1][1] + g[0][2]*g[2][1],
                 g[0][0]*g[0][2] + g[0][1]*g[1][2] + g[0][2]*g[2][2]],
                [g[1][0]*g[0][0] + g[1][1]*g[1][0] + g[1][2]*g[2][0],
                 g[1][0]*g[0][1] + g[1][1]*g[1][1] + g[1][2]*g[2][1],
                 g[1][0]*g[0][2] + g[1][1]*g[1][2] + g[1][2]*g[2][2]],
                [g[2][0]*g[0][0] + g[2][1]*g[1][0] + g[2][2]*g[2][0],
                 g[2][0]*g[0][1] + g[2][1]*g[1][1] + g[2][2]*g[2][1],
                 g[2][0]*g[0][2] + g[2][1]*g[1][2] + g[2][2]*g[2][2]],
            ];

            // Compute g^T g = g_ki g_kj (transpose product)
            let gtg = [
                [g[0][0]*g[0][0] + g[1][0]*g[1][0] + g[2][0]*g[2][0],
                 g[0][0]*g[0][1] + g[1][0]*g[1][1] + g[2][0]*g[2][1],
                 g[0][0]*g[0][2] + g[1][0]*g[1][2] + g[2][0]*g[2][2]],
                [g[0][1]*g[0][0] + g[1][1]*g[1][0] + g[2][1]*g[2][0],
                 g[0][1]*g[0][1] + g[1][1]*g[1][1] + g[2][1]*g[2][1],
                 g[0][1]*g[0][2] + g[1][1]*g[1][2] + g[2][1]*g[2][2]],
                [g[0][2]*g[0][0] + g[1][2]*g[1][0] + g[2][2]*g[2][0],
                 g[0][2]*g[0][1] + g[1][2]*g[1][1] + g[2][2]*g[2][1],
                 g[0][2]*g[0][2] + g[1][2]*g[1][2] + g[2][2]*g[2][2]],
            ];

            // S^d_ij = 0.5 * (g^2_ij + g^Tg_ij) - (1/3) δ_ij * trace(g^2)
            // trace(g^2) = g2[0][0] + g2[1][1] + g2[2][2]
            let trace_g2 = g2[0][0] + g2[1][1] + g2[2][2];
            let third_trace = trace_g2 / 3.0;

            let sd = [
                [0.5 * (g2[0][0] + gtg[0][0]) - third_trace,
                 0.5 * (g2[0][1] + gtg[0][1]),
                 0.5 * (g2[0][2] + gtg[0][2])],
                [0.5 * (g2[1][0] + gtg[1][0]),
                 0.5 * (g2[1][1] + gtg[1][1]) - third_trace,
                 0.5 * (g2[1][2] + gtg[1][2])],
                [0.5 * (g2[2][0] + gtg[2][0]),
                 0.5 * (g2[2][1] + gtg[2][1]),
                 0.5 * (g2[2][2] + gtg[2][2]) - third_trace],
            ];

            // S^d : S^d = S^d_ij S^d_ij
            let sd_sq = sd[0][0]*sd[0][0] + sd[0][1]*sd[0][1] + sd[0][2]*sd[0][2]
                      + sd[1][0]*sd[1][0] + sd[1][1]*sd[1][1] + sd[1][2]*sd[1][2]
                      + sd[2][0]*sd[2][0] + sd[2][1]*sd[2][1] + sd[2][2]*sd[2][2];

            // WALE formula
            let numerator = sd_sq.powf(1.5);  // (S^d : S^d)^(3/2)
            let denominator = s_sq.powf(2.5) + sd_sq.powf(1.25);  // (S:S)^(5/2) + (S^d:S^d)^(5/4)

            let mu_sgs = if denominator > 1e-20 {
                fluid.density * (self.c_w * delta).powi(2) * numerator / denominator
            } else {
                0.0
            };

            self.mu_sgs.values[i] = mu_sgs;
        }
    }
}

impl TurbulenceModel for WALEModel {
    fn name(&self) -> &str {
        "LES WALE"
    }

    fn num_equations(&self) -> usize {
        // Algebraic SGS model — no transport equations
        0
    }

    fn initialize(
        &mut self,
        mesh: &Mesh,
        _velocity: &VectorField,
        _fluid: &Fluid,
        _intensity: f64,
        _viscosity_ratio: f64,
    ) {
        let n_cells = mesh.num_cells();

        // Compute filter widths from cell volumes
        for i in 0..n_cells {
            self.filter_width[i] = mesh.cells[i].volume.cbrt();
        }

        // SGS viscosity starts at zero
        self.mu_sgs = ScalarField::zeros("mu_sgs", n_cells, mesh.num_boundary_faces());
    }

    fn effective_viscosity(&self, cell_index: usize, laminar_viscosity: f64) -> f64 {
        laminar_viscosity + self.mu_sgs.values[cell_index]
    }

    fn assemble_equations(
        &self,
        _mesh: &Mesh,
        _velocity: &VectorField,
        _fluid: &Fluid,
    ) -> Vec<LinearSystem> {
        Vec::new()
    }

    fn update_fields(&mut self, _solutions: &[Vec<f64>]) {
        // No transport equations for algebraic SGS models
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
        let c_k = 0.094;
        let delta = self.filter_width[cell_index];
        if delta > 1e-15 {
            let mu_sgs = self.mu_sgs.values[cell_index];
            let rho = 1.225;
            (mu_sgs / (rho * c_k * delta)).powi(2)
        } else {
            0.0
        }
    }

    fn turbulent_dissipation(&self, cell_index: usize) -> f64 {
        let k_sgs = self.turbulent_kinetic_energy(cell_index);
        let delta = self.filter_width[cell_index];
        let c_epsilon = 0.610;
        if k_sgs > 0.0 && delta > 1e-15 {
            c_epsilon * k_sgs.powf(1.5) / delta
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Cell, Face, Node};

    fn make_test_mesh(n_cells: usize) -> Mesh {
        let mut mesh = Mesh::new(3);
        for i in 0..n_cells {
            mesh.nodes.push(Node::new(i, [i as f64, 0.0, 0.0]));
            mesh.cells.push(Cell::new(
                i,
                [i as f64 + 0.5, 0.5, 0.0],
                1.0,
                vec![],
                vec![],
                vec![],
            ));
        }
        mesh
    }

    #[test]
    fn test_smagorinsky_name() {
        let model = SmagorinskyModel::new(10, 2);
        assert_eq!(model.name(), "LES Smagorinsky");
    }

    #[test]
    fn test_smagorinsky_no_equations() {
        let model = SmagorinskyModel::new(10, 2);
        assert_eq!(model.num_equations(), 0);
    }

    #[test]
    fn test_smagorinsky_constant() {
        let model = SmagorinskyModel::new(10, 2);
        assert!((model.c_s - 0.17).abs() < 1e-10);
    }

    #[test]
    fn test_wale_name() {
        let model = WALEModel::new(10, 2);
        assert_eq!(model.name(), "LES WALE");
    }

    #[test]
    fn test_wale_no_equations() {
        let model = WALEModel::new(10, 2);
        assert_eq!(model.num_equations(), 0);
    }

    #[test]
    fn test_wale_constant() {
        let model = WALEModel::new(10, 2);
        assert!((model.c_w - 0.325).abs() < 1e-10);
    }

    #[test]
    fn test_smagorinsky_filter_width() {
        let width = SmagorinskyModel::compute_filter_width(1.0);
        assert!((width - 1.0).abs() < 1e-10);

        let width = SmagorinskyModel::compute_filter_width(8.0);
        assert!((width - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_van_driest_damping() {
        // At y+ = 0, damping should be 0
        let f = SmagorinskyModel::van_driest_damping(0.0);
        assert!(f.abs() < 1e-10);

        // At large y+, damping should approach 1
        let f = SmagorinskyModel::van_driest_damping(100.0);
        assert!(f > 0.97);
    }

    #[test]
    fn test_smagorinsky_initialize() {
        let mut model = SmagorinskyModel::new(10, 2);
        let mesh = make_test_mesh(10);
        let velocity = VectorField::zeros("U", 10, 2);
        let fluid = Fluid::air();

        model.initialize(&mesh, &velocity, &fluid, 0.05, 10.0);

        // Filter widths should be computed from cell volumes
        for width in &model.filter_width {
            assert!(*width > 0.0);
        }
    }
}
