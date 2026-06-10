//! Turbulence modeling module for SyFluid CFD solver.
//!
//! This module provides turbulence closure models for the Reynolds-Averaged
//! Navier-Stokes (RANS) and Large Eddy Simulation (LES) approaches.
//!
//! # Supported Models
//!
//! - **Laminar**: No turbulence modeling (direct numerical simulation of laminar flows)
//! - **Spalart-Allmaras (SA)**: One-equation RANS model, well-suited for aerodynamic
//!   wall-bounded flows with adverse pressure gradients
//! - **k-ε family**: Two-equation RANS models (Standard, RNG, Realizable) suited for
//!   free shear flows and general-purpose engineering simulations
//! - **k-ω SST**: Two-equation RANS model blending k-ω near walls with k-ε in the
//!   free stream, excellent for aerodynamic flows with separation
//! - **LES models**: Sub-grid scale models (Smagorinsky, WALE) for scale-resolving
//!   simulations of turbulent flows
//!
//! # References
//!
//! - Spalart, P. R., & Allmaras, S. R. (1992). A one-equation turbulence model
//!   for aerodynamic flows. AIAA paper 1992-439.
//! - Menter, F. R. (1994). Two-equation eddy-viscosity turbulence models for
//!   engineering applications. AIAA Journal, 32(8), 1598-1605.
//! - Smagorinsky, J. (1963). General circulation experiments with the primitive
//!   equations. Monthly Weather Review, 91(3), 99-164.
//!
//! Author: Shiyuan

pub mod sa;
pub mod kepsilon;
pub mod komega;
pub mod les;

use crate::mesh::Mesh;
use crate::discretization::{LinearSystem, VectorField, green_gauss_gradient_vector, compute_face_mass_flux};
use crate::material::Fluid;

/// Turbulence model trait — all models implement this interface.
///
/// This trait defines the contract that every turbulence model must satisfy,
/// enabling polymorphic treatment of different closure approaches within the
/// solver framework. Each model provides:
/// - Initialization of turbulence variable fields from freestream conditions
/// - Computation of the effective (turbulent + laminar) viscosity
/// - Assembly of transport equations for the model's turbulence variables
/// - Source terms for the momentum equations
/// - Wall-function diagnostics (y+)
///
/// # Implementation Notes
///
/// Implementors must ensure that:
/// - `num_equations()` returns the correct count of transport equations
/// - `assemble_equations()` returns exactly that many `LinearSystem` instances
/// - `update_fields()` consumes the solution vectors in the same order as
///   `assemble_equations()` produces them
/// - All methods handle out-of-range indices gracefully (no panics in production)
pub trait TurbulenceModel: Send + Sync {
    /// Returns the name of the turbulence model.
    fn name(&self) -> &str;

    /// Returns the number of transport equations solved by this model.
    ///
    /// - Laminar: 0
    /// - Spalart-Allmaras: 1 (modified turbulent viscosity ν̃)
    /// - k-ε / k-ω: 2 (k and ε, or k and ω)
    /// - LES: 0 (algebraic SGS models) or 1 (dynamic models)
    fn num_equations(&self) -> usize;

    /// Initialize turbulence fields based on initial/freestream conditions.
    ///
    /// # Arguments
    ///
    /// * `mesh` - The computational mesh
    /// * `velocity` - The initial velocity field
    /// * `fluid` - Fluid properties (density, viscosity)
    /// * `intensity` - Turbulence intensity I = u'/U (typical: 0.01–0.1)
    /// * `viscosity_ratio` - Ratio of turbulent to laminar viscosity μ_t/μ
    ///   (typical: 1–10 for external flows, 10–100 for internal flows)
    fn initialize(
        &mut self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
        intensity: f64,
        viscosity_ratio: f64,
    );

    /// Compute the effective (turbulent + laminar) viscosity at a cell.
    ///
    /// Returns μ_eff = μ + μ_t, where μ_t is the eddy viscosity
    /// computed by the turbulence model.
    fn effective_viscosity(&self, cell_index: usize, laminar_viscosity: f64) -> f64;

    /// Assemble the transport equations for all turbulence variables.
    ///
    /// Returns a vector of `LinearSystem` instances, one per transport equation.
    /// The order of systems must match the order expected by `update_fields()`.
    ///
    /// Each linear system represents the discretized form:
    /// a_P · φ_P + Σ a_nb · φ_nb = b_P
    fn assemble_equations(
        &self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
    ) -> Vec<LinearSystem>;

    /// Update turbulence fields after solving the transport equations.
    ///
    /// # Arguments
    ///
    /// * `solutions` - Solution vectors from the linear solver, one per
    ///   transport equation, in the same order as produced by
    ///   `assemble_equations()`
    fn update_fields(&mut self, solutions: &[Vec<f64>]);

    /// Get turbulence source terms for the momentum equations at a cell.
    ///
    /// Returns the contribution of the turbulence model to the momentum
    /// equation source term as a 3-component vector [S_x, S_y, S_z].
    /// For most RANS models, this is zero since turbulence effects enter
    /// through the effective viscosity in the diffusion term.
    fn momentum_source(&self, cell_index: usize) -> [f64; 3];

    /// Compute the wall y+ value at a boundary face.
    ///
    /// y+ = u_τ · y / ν, where u_τ is the friction velocity and y is the
    /// wall-normal distance. This diagnostic is essential for assessing
    /// mesh resolution adequacy near walls.
    fn y_plus(
        &self,
        face_index: usize,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
    ) -> f64;

    /// Get the turbulent kinetic energy k at a cell [m²/s²].
    ///
    /// For one-equation models (SA), k is estimated from the eddy viscosity.
    /// For LES, k represents the resolved turbulent kinetic energy.
    fn turbulent_kinetic_energy(&self, cell_index: usize) -> f64;

    /// Get the turbulent dissipation rate ε at a cell [m²/s³].
    ///
    /// For models that do not directly transport ε (SA, k-ω), the
    /// dissipation rate is estimated from the available turbulence quantities.
    fn turbulent_dissipation(&self, cell_index: usize) -> f64;
}

/// Helper: compute velocity magnitude at a cell from a VectorField.
///
/// The VectorField stores components as separate ScalarFields (x, y, z).
fn velocity_magnitude(velocity: &VectorField, cell_index: usize) -> f64 {
    let vx = velocity.x.values[cell_index];
    let vy = velocity.y.values[cell_index];
    let vz = velocity.z.values[cell_index];
    (vx * vx + vy * vy + vz * vz).sqrt()
}

/// Compute the strain rate magnitude |S| from the velocity gradient tensor.
///
/// |S| = sqrt(2 * S_ij * S_ij), where S_ij = 0.5 * (∂u_i/∂x_j + ∂u_j/∂x_i)
fn strain_rate_magnitude(vel_grad: &[[f64; 3]; 3]) -> f64 {
    let s11 = vel_grad[0][0];
    let s22 = vel_grad[1][1];
    let s33 = vel_grad[2][2];
    let s12 = 0.5 * (vel_grad[0][1] + vel_grad[1][0]);
    let s13 = 0.5 * (vel_grad[0][2] + vel_grad[2][0]);
    let s23 = 0.5 * (vel_grad[1][2] + vel_grad[2][1]);
    (2.0 * (s11 * s11 + s22 * s22 + s33 * s33 + 2.0 * (s12 * s12 + s13 * s13 + s23 * s23))).sqrt()
}

/// Compute the strain rate magnitude field from velocity using Green-Gauss gradient.
fn compute_strain_rate_field(velocity: &VectorField, mesh: &Mesh) -> Vec<f64> {
    let vel_grad = green_gauss_gradient_vector(velocity, mesh);
    let n = mesh.num_cells();
    let mut strain = vec![0.0; n];
    for i in 0..n {
        strain[i] = strain_rate_magnitude(&vel_grad[i]);
    }
    strain
}

/// Compute face mass fluxes including density: F_f = ρ * U_f · S_f
fn compute_density_mass_flux(mesh: &Mesh, velocity: &VectorField, density: f64) -> Vec<f64> {
    let base_flux = compute_face_mass_flux(velocity, mesh);
    base_flux.iter().map(|&f| density * f).collect()
}

/// Compute the harmonic mean of two positive values.
fn harmonic_mean(a: f64, b: f64) -> f64 {
    if a + b < 1e-30 { 0.0 } else { 2.0 * a * b / (a + b) }
}

/// Build a mapping from face index to boundary value index.
fn build_boundary_index_map(mesh: &Mesh) -> Vec<usize> {
    let n_faces = mesh.num_faces();
    let mut mapping = vec![0usize; n_faces];
    let mut bidx = 0;
    for face in &mesh.faces {
        if face.is_boundary() {
            mapping[face.index] = bidx;
            bidx += 1;
        }
    }
    mapping
}

/// Add convection + diffusion contributions for an internal face to a linear system.
///
/// Uses upwind convection and central-difference (orthogonal) diffusion.
/// The equation form is: A * φ = rhs, where the net flux leaving each cell
/// through face f is accumulated into the matrix.
fn add_convection_diffusion_face(
    system: &mut LinearSystem,
    owner: usize,
    neighbor: usize,
    mass_flux: f64,
    diff_coeff: f64,
) {
    if mass_flux >= 0.0 {
        system.matrix.add_entry(owner, owner, mass_flux + diff_coeff);
        system.matrix.add_entry(owner, neighbor, -diff_coeff);
        system.matrix.add_entry(neighbor, owner, -(mass_flux + diff_coeff));
        system.matrix.add_entry(neighbor, neighbor, diff_coeff);
    } else {
        system.matrix.add_entry(owner, owner, diff_coeff);
        system.matrix.add_entry(owner, neighbor, mass_flux - diff_coeff);
        system.matrix.add_entry(neighbor, owner, -diff_coeff);
        system.matrix.add_entry(neighbor, neighbor, diff_coeff - mass_flux);
    }
}

/// Add boundary face convection contribution (zero gradient BC for diffusion).
fn add_boundary_convection(
    system: &mut LinearSystem,
    owner: usize,
    mass_flux: f64,
    boundary_value: f64,
) {
    if mass_flux >= 0.0 {
        system.matrix.add_entry(owner, owner, mass_flux);
    } else {
        // Inflow: use boundary value, contributes to RHS
        system.rhs[owner] -= mass_flux * boundary_value;
    }
}

/// Compute the orthogonal diffusion coefficient for an internal face.
fn compute_diffusion_coeff(
    mesh: &Mesh,
    owner: usize,
    neighbor: usize,
    gamma_eff: f64,
) -> f64 {
    let co = mesh.cells[owner].center;
    let cn = mesh.cells[neighbor].center;
    let d_on = [cn[0] - co[0], cn[1] - co[1], cn[2] - co[2]];
    let d_on_mag = (d_on[0] * d_on[0] + d_on[1] * d_on[1] + d_on[2] * d_on[2]).sqrt();
    if d_on_mag < 1e-30 { return 0.0; }

    // Find the face between owner and neighbor to get area vector
    let mut sf = [0.0f64; 3];
    for &fi in &mesh.cells[owner].face_indices {
        let face = &mesh.faces[fi];
        if face.neighbor == Some(neighbor) || face.owner == neighbor {
            sf = face.area_vector;
            break;
        }
    }

    let e_on = [d_on[0] / d_on_mag, d_on[1] / d_on_mag, d_on[2] / d_on_mag];
    let sf_orth = sf[0] * e_on[0] + sf[1] * e_on[1] + sf[2] * e_on[2];
    (gamma_eff * sf_orth / d_on_mag).max(0.0)
}

/// Laminar (no turbulence) model.
///
/// This is a fully functional model that simply returns the laminar viscosity
/// with no turbulent contribution. It is used for:
/// - Laminar flow simulations
/// - Direct Numerical Simulation (DNS) where all scales are resolved
/// - Debugging and verification of the base solver
///
/// All turbulence-related quantities are zero.
#[derive(Debug, Clone, Default)]
pub struct LaminarModel;

impl LaminarModel {
    /// Create a new laminar model instance.
    pub fn new() -> Self {
        Self
    }
}

impl TurbulenceModel for LaminarModel {
    fn name(&self) -> &str {
        "Laminar"
    }

    fn num_equations(&self) -> usize {
        0
    }

    fn initialize(
        &mut self,
        _mesh: &Mesh,
        _velocity: &VectorField,
        _fluid: &Fluid,
        _intensity: f64,
        _viscosity_ratio: f64,
    ) {
        // No turbulence variables to initialize for laminar flow
    }

    fn effective_viscosity(&self, _cell_index: usize, laminar_viscosity: f64) -> f64 {
        // No turbulent viscosity contribution — return laminar viscosity unchanged
        laminar_viscosity
    }

    fn assemble_equations(
        &self,
        _mesh: &Mesh,
        _velocity: &VectorField,
        _fluid: &Fluid,
    ) -> Vec<LinearSystem> {
        // No transport equations for laminar flow
        Vec::new()
    }

    fn update_fields(&mut self, _solutions: &[Vec<f64>]) {
        // No turbulence fields to update for laminar flow
    }

    fn momentum_source(&self, _cell_index: usize) -> [f64; 3] {
        // No turbulence source terms for laminar flow
        [0.0; 3]
    }

    fn y_plus(
        &self,
        _face_index: usize,
        _mesh: &Mesh,
        _velocity: &VectorField,
        _fluid: &Fluid,
    ) -> f64 {
        // y+ is not meaningful for laminar flow; return 0.0
        0.0
    }

    fn turbulent_kinetic_energy(&self, _cell_index: usize) -> f64 {
        0.0
    }

    fn turbulent_dissipation(&self, _cell_index: usize) -> f64 {
        0.0
    }
}

/// Enumeration of available turbulence model types.
///
/// Used for configuration and factory construction of turbulence models.
#[derive(Debug, Clone, PartialEq)]
pub enum TurbulenceModelType {
    /// No turbulence model (laminar flow)
    Laminar,
    /// Spalart-Allmaras one-equation model
    SpalartAllmaras,
    /// Standard k-ε model (Launder & Sharma, 1974)
    KEpsilonStandard,
    /// RNG k-ε model (Yakhot & Orszag, 1986)
    KEpsilonRNG,
    /// Realizable k-ε model (Shih et al., 1995)
    KEpsilonRealizable,
    /// k-ω SST model (Menter, 1994)
    KOmegaSST,
    /// LES with Smagorinsky sub-grid scale model
    LesSmagorinsky,
    /// LES with Wall-Adapting Local Eddy-viscosity (WALE) model
    LesWALE,
}

impl TurbulenceModelType {
    /// Construct a turbulence model instance from this type specifier.
    ///
    /// # Arguments
    ///
    /// * `n_cells` - Number of cells in the mesh (used to allocate field storage)
    /// * `n_boundary_faces` - Number of boundary faces (for boundary value storage)
    ///
    /// # Returns
    ///
    /// A boxed turbulence model ready for initialization.
    pub fn create_model(&self, n_cells: usize, n_boundary_faces: usize) -> Box<dyn TurbulenceModel> {
        match self {
            TurbulenceModelType::Laminar => Box::new(LaminarModel::new()),
            TurbulenceModelType::SpalartAllmaras => {
                Box::new(sa::SpalartAllmarasModel::new(n_cells, n_boundary_faces))
            }
            TurbulenceModelType::KEpsilonStandard => {
                Box::new(kepsilon::StandardKEpsilon::new(n_cells, n_boundary_faces))
            }
            TurbulenceModelType::KEpsilonRNG => {
                Box::new(kepsilon::RngKEpsilon::new(n_cells, n_boundary_faces))
            }
            TurbulenceModelType::KEpsilonRealizable => {
                Box::new(kepsilon::RealizableKEpsilon::new(n_cells, n_boundary_faces))
            }
            TurbulenceModelType::KOmegaSST => {
                Box::new(komega::KOmegaSST::new(n_cells, n_boundary_faces))
            }
            TurbulenceModelType::LesSmagorinsky => {
                Box::new(les::SmagorinskyModel::new(n_cells, n_boundary_faces))
            }
            TurbulenceModelType::LesWALE => {
                Box::new(les::WALEModel::new(n_cells, n_boundary_faces))
            }
        }
    }

    /// Returns the number of transport equations for this model type.
    pub fn num_equations(&self) -> usize {
        match self {
            TurbulenceModelType::Laminar => 0,
            TurbulenceModelType::SpalartAllmaras => 1,
            TurbulenceModelType::KEpsilonStandard
            | TurbulenceModelType::KEpsilonRNG
            | TurbulenceModelType::KEpsilonRealizable
            | TurbulenceModelType::KOmegaSST => 2,
            TurbulenceModelType::LesSmagorinsky | TurbulenceModelType::LesWALE => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_laminar_model_name() {
        let model = LaminarModel::new();
        assert_eq!(model.name(), "Laminar");
    }

    #[test]
    fn test_laminar_model_no_equations() {
        let model = LaminarModel::new();
        assert_eq!(model.num_equations(), 0);
    }

    #[test]
    fn test_laminar_effective_viscosity() {
        let model = LaminarModel::new();
        let mu_laminar = 1.8e-5;
        assert_eq!(model.effective_viscosity(0, mu_laminar), mu_laminar);
    }

    #[test]
    fn test_laminar_momentum_source() {
        let model = LaminarModel::new();
        assert_eq!(model.momentum_source(0), [0.0; 3]);
    }

    #[test]
    fn test_laminar_turbulence_quantities() {
        let model = LaminarModel::new();
        assert_eq!(model.turbulent_kinetic_energy(0), 0.0);
        assert_eq!(model.turbulent_dissipation(0), 0.0);
    }

    #[test]
    fn test_model_type_num_equations() {
        assert_eq!(TurbulenceModelType::Laminar.num_equations(), 0);
        assert_eq!(TurbulenceModelType::SpalartAllmaras.num_equations(), 1);
        assert_eq!(TurbulenceModelType::KEpsilonStandard.num_equations(), 2);
        assert_eq!(TurbulenceModelType::KOmegaSST.num_equations(), 2);
        assert_eq!(TurbulenceModelType::LesSmagorinsky.num_equations(), 0);
    }

    #[test]
    fn test_create_laminar_model() {
        let model_type = TurbulenceModelType::Laminar;
        let model = model_type.create_model(100, 10);
        assert_eq!(model.name(), "Laminar");
        assert_eq!(model.num_equations(), 0);
    }

    #[test]
    fn test_velocity_magnitude_helper() {
        let v = VectorField::constant("U", 3, 1, 3.0, 4.0, 0.0);
        let mag = velocity_magnitude(&v, 0);
        assert!((mag - 5.0).abs() < 1e-12);
    }
}
