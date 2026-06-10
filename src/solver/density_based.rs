//! Density-based solver for compressible flow (Ma > 0.3).
//!
//! This module implements a density-based compressible flow solver using
//! the finite volume method on unstructured meshes. It is designed for
//! transonic, supersonic, and hypersonic flows where compressibility
//! effects are significant.
//!
//! # Key Components
//!
//! - [`ConservativeState`] — Storage for the conservative variables
//!   (ρ, ρu, ρv, ρw, ρE) with methods to recover primitive quantities.
//! - [`roe_flux`] — Roe approximate Riemann solver for inviscid flux
//!   computation at cell faces.
//! - [`euler_flux`] — Inviscid (Euler) flux for a given state and face normal.
//! - [`DensityBasedSolver`] — The main solver struct that drives the
//!   time-marching loop.
//! - [`DensityBasedConfig`] — Configuration including CFL number, time-marching
//!   scheme, and spatial discretization.
//!
//! # Spatial Discretization
//!
//! Inviscid fluxes are computed using the Roe approximate Riemann solver with
//! MUSCL (Monotonic Upstream-centered Scheme for Conservation Laws) reconstruction
//! for second-order spatial accuracy. The minmod limiter is applied to suppress
//! spurious oscillations near discontinuities.
//!
//! # Time Marching
//!
//! Three time-marching schemes are supported:
//! - **Explicit Euler** — First-order, simple but restrictive CFL limit.
//! - **Implicit Euler** — First-order, allows larger time steps but requires
//!   linearization of the flux Jacobian.
//! - **Runge-Kutta 4** — Fourth-order, provides excellent accuracy for
//!   transient simulations.
//!
//! # Equation of State
//!
//! The ideal gas equation of state is used:
//!
//! ```text
//! p = ρ R T = (γ - 1) ρ e
//! ```
//!
//! where `e` is the specific internal energy and `γ` is the ratio of specific
//! heats (1.4 for diatomic gases like air).
//!
//! # Author
//!
//! Shiyuan

use crate::material::Fluid;
use crate::mesh::Mesh;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors that can occur during the density-based solution process.
#[derive(Debug, thiserror::Error)]
pub enum DensitySolverError {
    /// The solver failed to converge within the allowed iterations.
    #[error("density-based solver did not converge after {iterations} iterations (max residual = {max_residual:.6e})")]
    NotConverged {
        /// Number of iterations attempted.
        iterations: usize,
        /// Maximum residual across all equations.
        max_residual: f64,
    },

    /// A negative density was detected, indicating an unphysical solution.
    #[error("negative density detected at cell {cell_index}: density = {density:.6e}")]
    NegativeDensity {
        /// Index of the cell with negative density.
        cell_index: usize,
        /// The negative density value.
        density: f64,
    },

    /// A negative pressure was detected, indicating an unphysical solution.
    #[error("negative pressure detected at cell {cell_index}: pressure = {pressure:.6e}")]
    NegativePressure {
        /// Index of the cell with negative pressure.
        cell_index: usize,
        /// The negative pressure value.
        pressure: f64,
    },

    /// Invalid configuration parameter.
    #[error("invalid configuration: {message}")]
    InvalidConfig {
        /// Description of the problem.
        message: String,
    },

    /// A dimension mismatch was detected.
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch {
        /// Expected dimension.
        expected: usize,
        /// Actual dimension.
        got: usize,
    },
}

// ---------------------------------------------------------------------------
// Conservative state
// ---------------------------------------------------------------------------

/// Conservative variables for compressible flow.
///
/// Stores the five conservative variables per cell:
/// - `density`     — ρ   (mass per unit volume)
/// - `momentum_x`  — ρu  (x-momentum per unit volume)
/// - `momentum_y`  — ρv  (y-momentum per unit volume)
/// - `momentum_z`  — ρw  (z-momentum per unit volume)
/// - `energy`      — ρE  (total energy per unit volume)
///
/// The total energy `E = e + ½(u² + v² + w²)` includes both internal
/// energy and kinetic energy.
#[derive(Debug, Clone)]
pub struct ConservativeState {
    /// Density ρ [kg/m³].
    pub density: Vec<f64>,
    /// X-momentum ρu [kg/(m²·s)].
    pub momentum_x: Vec<f64>,
    /// Y-momentum ρv [kg/(m²·s)].
    pub momentum_y: Vec<f64>,
    /// Z-momentum ρw [kg/(m²·s)].
    pub momentum_z: Vec<f64>,
    /// Total energy ρE [J/m³].
    pub energy: Vec<f64>,
}

impl ConservativeState {
    /// Create a new `ConservativeState` with all variables initialised to zero.
    ///
    /// # Arguments
    ///
    /// * `n_cells` — Number of cells in the mesh.
    pub fn new(n_cells: usize) -> Self {
        Self {
            density: vec![0.0; n_cells],
            momentum_x: vec![0.0; n_cells],
            momentum_y: vec![0.0; n_cells],
            momentum_z: vec![0.0; n_cells],
            energy: vec![0.0; n_cells],
        }
    }

    /// Compute the pressure at a given cell from the conservative variables.
    ///
    /// Uses the ideal gas equation of state:
    ///
    /// ```text
    /// p = (γ - 1) [ρE - ½ ρ (u² + v² + w²)]
    /// ```
    ///
    /// # Arguments
    ///
    /// * `gamma`      — Ratio of specific heats (1.4 for air).
    /// * `cell_index` — Index of the cell.
    pub fn pressure(&self, gamma: f64, cell_index: usize) -> f64 {
        let rho = self.density[cell_index];
        let rhou = self.momentum_x[cell_index];
        let rhov = self.momentum_y[cell_index];
        let rhow = self.momentum_z[cell_index];
        let rho_e = self.energy[cell_index];

        let kinetic = 0.5 * (rhou * rhou + rhov * rhov + rhow * rhow) / rho.max(1e-30);
        (gamma - 1.0) * (rho_e - kinetic)
    }

    /// Compute the velocity vector at a given cell.
    ///
    /// Returns `[u, v, w]` where `u = (ρu)/ρ`, etc.
    ///
    /// # Arguments
    ///
    /// * `cell_index` — Index of the cell.
    pub fn velocity(&self, cell_index: usize) -> [f64; 3] {
        let rho = self.density[cell_index].max(1e-30);
        [
            self.momentum_x[cell_index] / rho,
            self.momentum_y[cell_index] / rho,
            self.momentum_z[cell_index] / rho,
        ]
    }

    /// Compute the temperature at a given cell.
    ///
    /// Uses the ideal gas law: `T = p / (ρ R)`.
    ///
    /// # Arguments
    ///
    /// * `gamma`      — Ratio of specific heats.
    /// * `r_gas`      — Specific gas constant [J/(kg·K)].
    /// * `cell_index` — Index of the cell.
    pub fn temperature(&self, gamma: f64, r_gas: f64, cell_index: usize) -> f64 {
        let p = self.pressure(gamma, cell_index);
        let rho = self.density[cell_index].max(1e-30);
        p / (rho * r_gas)
    }

    /// Compute the Mach number at a given cell.
    ///
    /// `Ma = |V| / a`, where `a` is the speed of sound.
    ///
    /// # Arguments
    ///
    /// * `gamma`      — Ratio of specific heats.
    /// * `cell_index` — Index of the cell.
    pub fn mach_number(&self, gamma: f64, cell_index: usize) -> f64 {
        let vel = self.velocity(cell_index);
        let speed = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt();
        let a = self.speed_of_sound(gamma, cell_index);
        speed / a.max(1e-30)
    }

    /// Compute the speed of sound at a given cell.
    ///
    /// `a = sqrt(γ p / ρ)`.
    ///
    /// # Arguments
    ///
    /// * `gamma`      — Ratio of specific heats.
    /// * `cell_index` — Index of the cell.
    pub fn speed_of_sound(&self, gamma: f64, cell_index: usize) -> f64 {
        let p = self.pressure(gamma, cell_index).max(0.0);
        let rho = self.density[cell_index].max(1e-30);
        (gamma * p / rho).sqrt()
    }

    /// Extract the conservative state as a 5-element array for a given cell.
    fn as_array(&self, cell_index: usize) -> [f64; 5] {
        [
            self.density[cell_index],
            self.momentum_x[cell_index],
            self.momentum_y[cell_index],
            self.momentum_z[cell_index],
            self.energy[cell_index],
        ]
    }

    /// Set the conservative state from a 5-element array for a given cell.
    #[allow(dead_code)]
    fn set_from_array(&mut self, cell_index: usize, state: &[f64; 5]) {
        self.density[cell_index] = state[0];
        self.momentum_x[cell_index] = state[1];
        self.momentum_y[cell_index] = state[2];
        self.momentum_z[cell_index] = state[3];
        self.energy[cell_index] = state[4];
    }
}

// ---------------------------------------------------------------------------
// Euler flux
// ---------------------------------------------------------------------------

/// Compute the inviscid (Euler) flux for a given state and face normal.
///
/// The Euler flux in the direction of the face normal **n** is:
///
/// ```text
/// F = [ ρV_n,
///       ρu V_n + p n_x,
///       ρv V_n + p n_y,
///       ρw V_n + p n_z,
///       (ρE + p) V_n ]
/// ```
///
/// where `V_n = u·n_x + v·n_y + w·n_z` is the velocity component normal
/// to the face.
///
/// # Arguments
///
/// * `state` — Conservative variables `[ρ, ρu, ρv, ρw, ρE]`.
/// * `normal` — Face normal vector `[n_x, n_y, n_z]` (not necessarily unit).
/// * `gamma`  — Ratio of specific heats.
pub fn euler_flux(state: &[f64; 5], normal: &[f64; 3], gamma: f64) -> [f64; 5] {
    let rho = state[0].max(1e-30);
    let rhou = state[1];
    let rhov = state[2];
    let rhow = state[3];
    let rho_e = state[4];

    let u = rhou / rho;
    let v = rhov / rho;
    let w = rhow / rho;

    let kinetic = 0.5 * (u * u + v * v + w * w);
    let p = (gamma - 1.0) * (rho_e - rho * kinetic);
    let h_total = (rho_e + p) / rho; // total enthalpy per unit mass

    let v_n = u * normal[0] + v * normal[1] + w * normal[2];

    [
        rho * v_n,
        rhou * v_n + p * normal[0],
        rhov * v_n + p * normal[1],
        rhow * v_n + p * normal[2],
        rho * h_total * v_n,
    ]
}

// ---------------------------------------------------------------------------
// Roe flux
// ---------------------------------------------------------------------------

/// Compute the Roe approximate Riemann solver flux at a face.
///
/// The Roe flux is:
///
/// ```text
/// F_Roe = ½ (F_L + F_R) - ½ |Ã| (U_R - U_L)
/// ```
///
/// where `Ã` is the Roe-averaged flux Jacobian and `|Ã|` is its absolute
/// value (eigenvalue-based dissipation). The Roe averages ensure that the
/// linearized Jacobian exactly satisfies the jump condition for a single
/// contact discontinuity.
///
/// # Entropy Fix
///
/// Harten's entropy fix is applied to prevent expansion shocks at sonic
/// points, where eigenvalues change sign. The fix replaces eigenvalues
/// near zero with a smooth parabolic function.
///
/// # Arguments
///
/// * `left_state`  — Conservative variables on the left side `[ρ, ρu, ρv, ρw, ρE]`.
/// * `right_state` — Conservative variables on the right side `[ρ, ρu, ρv, ρw, ρE]`.
/// * `normal`      — Face normal vector `[n_x, n_y, n_z]` (not necessarily unit).
/// * `gamma`       — Ratio of specific heats.
///
/// # Returns
///
/// The numerical flux vector `[F_ρ, F_ρu, F_ρv, F_ρw, F_ρE]`.
pub fn roe_flux(
    left_state: &[f64; 5],
    right_state: &[f64; 5],
    normal: &[f64; 3],
    gamma: f64,
) -> [f64; 5] {
    // --- Compute left and right primitive quantities ---
    let rho_l = left_state[0].max(1e-30);
    let u_l = left_state[1] / rho_l;
    let v_l = left_state[2] / rho_l;
    let w_l = left_state[3] / rho_l;
    let ke_l = 0.5 * (u_l * u_l + v_l * v_l + w_l * w_l);
    let p_l = (gamma - 1.0) * (left_state[4] - rho_l * ke_l);
    let h_l = (left_state[4] + p_l) / rho_l; // total enthalpy per unit mass

    let rho_r = right_state[0].max(1e-30);
    let u_r = right_state[1] / rho_r;
    let v_r = right_state[2] / rho_r;
    let w_r = right_state[3] / rho_r;
    let ke_r = 0.5 * (u_r * u_r + v_r * v_r + w_r * w_r);
    let p_r = (gamma - 1.0) * (right_state[4] - rho_r * ke_r);
    let h_r = (right_state[4] + p_r) / rho_r;

    // --- Compute normal magnitude ---
    let n_sq = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    let n_mag = n_sq.sqrt().max(1e-30);
    let nx = normal[0] / n_mag;
    let ny = normal[1] / n_mag;
    let nz = normal[2] / n_mag;

    // --- Roe averages ---
    let sqrt_rho_l = rho_l.sqrt();
    let sqrt_rho_r = rho_r.sqrt();
    let denom = sqrt_rho_l + sqrt_rho_r;

    let rho_roe = sqrt_rho_l * sqrt_rho_r;
    let u_roe = (sqrt_rho_l * u_l + sqrt_rho_r * u_r) / denom;
    let v_roe = (sqrt_rho_l * v_l + sqrt_rho_r * v_r) / denom;
    let w_roe = (sqrt_rho_l * w_l + sqrt_rho_r * w_r) / denom;
    let h_roe = (sqrt_rho_l * h_l + sqrt_rho_r * h_r) / denom;

    // Speed of sound from Roe-averaged total enthalpy:
    // a² = (γ-1)(h - ½(u² + v² + w²))
    let ke_roe = 0.5 * (u_roe * u_roe + v_roe * v_roe + w_roe * w_roe);
    let a_roe_sq = (gamma - 1.0) * (h_roe - ke_roe);
    let a_roe = a_roe_sq.max(1e-30).sqrt();

    // Normal velocity in Roe-averaged state
    let vn_roe = u_roe * nx + v_roe * ny + w_roe * nz;

    // --- Eigenvalues ---
    let lam1 = vn_roe - a_roe; // acoustic (left-running)
    let lam2 = vn_roe;         // entropy
    let lam3 = vn_roe;         // shear (u)
    let lam4 = vn_roe;         // shear (v)
    let lam5 = vn_roe + a_roe; // acoustic (right-running)

    // Harten's entropy fix: replace |λ| near zero with a smooth function
    let eps = 0.1 * a_roe;
    let abs_lam1 = entropy_fix(lam1, eps);
    let abs_lam2 = entropy_fix(lam2, eps);
    let abs_lam3 = entropy_fix(lam3, eps);
    let abs_lam4 = entropy_fix(lam4, eps);
    let abs_lam5 = entropy_fix(lam5, eps);

    // --- Jump in conservative variables ---
    let drho = right_state[0] - left_state[0];
    let _drhou = right_state[1] - left_state[1];
    let _drhov = right_state[2] - left_state[2];
    let _drhow = right_state[3] - left_state[3];
    let _drhoe = right_state[4] - left_state[4];

    // --- Project jumps into characteristic variables ---
    // The wave strengths (α_k) for the Roe decomposition:
    let dp = p_r - p_l;
    let dvn = (u_r - u_l) * nx + (v_r - v_l) * ny + (w_r - w_l) * nz;

    // α₁ = Δp/(2a²) - ρ_roe ΔV_n / (2a)
    // α₂ = Δρ - Δp/a²
    // α₅ = Δp/(2a²) + ρ_roe ΔV_n / (2a)
    let alpha1 = (dp - rho_roe * a_roe * dvn) / (2.0 * a_roe_sq);
    let alpha2 = drho - dp / a_roe_sq;
    let alpha5 = (dp + rho_roe * a_roe * dvn) / (2.0 * a_roe_sq);

    // Tangential velocity jumps
    let du_t1 = (u_r - u_l) - dvn * nx;
    let du_t2 = (v_r - v_l) - dvn * ny;
    let du_t3 = (w_r - w_l) - dvn * nz;

    // --- Right eigenvectors × wave strengths ---
    // Wave 1 (left acoustic): r₁ = [1, u-a·nx, v-a·ny, w-a·nz, h-a·V_n]
    let r1_0 = alpha1;
    let r1_1 = alpha1 * (u_roe - a_roe * nx);
    let r1_2 = alpha1 * (v_roe - a_roe * ny);
    let r1_3 = alpha1 * (w_roe - a_roe * nz);
    let r1_4 = alpha1 * (h_roe - a_roe * vn_roe);

    // Wave 2 (entropy): r₂ = [1, u, v, w, ½(u²+v²+w²)]
    let r2_0 = alpha2;
    let r2_1 = alpha2 * u_roe;
    let r2_2 = alpha2 * v_roe;
    let r2_3 = alpha2 * w_roe;
    let r2_4 = alpha2 * ke_roe;

    // Waves 3,4 (shear): r₃ = [0, Δu_t_x, Δu_t_y, Δu_t_z, u·Δu_t_x + v·Δu_t_y + w·Δu_t_z]
    let r34_0 = 0.0;
    let r34_1 = rho_roe * du_t1;
    let r34_2 = rho_roe * du_t2;
    let r34_3 = rho_roe * du_t3;
    let r34_4 = rho_roe * (u_roe * du_t1 + v_roe * du_t2 + w_roe * du_t3);

    // Wave 5 (right acoustic): r₅ = [1, u+a·nx, v+a·ny, w+a·nz, h+a·V_n]
    let r5_0 = alpha5;
    let r5_1 = alpha5 * (u_roe + a_roe * nx);
    let r5_2 = alpha5 * (v_roe + a_roe * ny);
    let r5_3 = alpha5 * (w_roe + a_roe * nz);
    let r5_4 = alpha5 * (h_roe + a_roe * vn_roe);

    // --- Dissipation: Σ |λ_k| α_k r_k ---
    let diss0 = abs_lam1 * r1_0 + abs_lam2 * r2_0 + abs_lam3 * r34_0 + abs_lam4 * r34_0 + abs_lam5 * r5_0;
    let diss1 = abs_lam1 * r1_1 + abs_lam2 * r2_1 + abs_lam3 * r34_1 + abs_lam4 * r34_1 + abs_lam5 * r5_1;
    let diss2 = abs_lam1 * r1_2 + abs_lam2 * r2_2 + abs_lam3 * r34_2 + abs_lam4 * r34_2 + abs_lam5 * r5_2;
    let diss3 = abs_lam1 * r1_3 + abs_lam2 * r2_3 + abs_lam3 * r34_3 + abs_lam4 * r34_3 + abs_lam5 * r5_3;
    let diss4 = abs_lam1 * r1_4 + abs_lam2 * r2_4 + abs_lam3 * r34_4 + abs_lam4 * r34_4 + abs_lam5 * r5_4;

    // --- Average flux ---
    let flux_l = euler_flux(left_state, normal, gamma);
    let flux_r = euler_flux(right_state, normal, gamma);

    // Scale dissipation by normal magnitude (since we normalized the normal)
    [
        0.5 * (flux_l[0] + flux_r[0]) - 0.5 * diss0 * n_mag,
        0.5 * (flux_l[1] + flux_r[1]) - 0.5 * diss1 * n_mag,
        0.5 * (flux_l[2] + flux_r[2]) - 0.5 * diss2 * n_mag,
        0.5 * (flux_l[3] + flux_r[3]) - 0.5 * diss3 * n_mag,
        0.5 * (flux_l[4] + flux_r[4]) - 0.5 * diss4 * n_mag,
    ]
}

/// Harten's entropy fix for a single eigenvalue.
///
/// Prevents expansion shocks at sonic points by replacing the absolute
/// value function near zero with a smooth parabolic curve:
///
/// ```text
/// |λ|_fix = { |λ|              if |λ| ≥ ε
///           { (λ² + ε²) / (2ε) if |λ| < ε
/// ```
fn entropy_fix(lambda: f64, epsilon: f64) -> f64 {
    let abs_lambda = lambda.abs();
    if abs_lambda >= epsilon {
        abs_lambda
    } else {
        (lambda * lambda + epsilon * epsilon) / (2.0 * epsilon)
    }
}

// ---------------------------------------------------------------------------
// MUSCL reconstruction
// ---------------------------------------------------------------------------

/// MUSCL (Monotonic Upstream-centered Scheme for Conservation Laws)
/// reconstruction for second-order spatial accuracy.
///
/// Given the cell-center values on the left and right of a face, and
/// their respective gradients, this function extrapolates the state
/// to the face from each side. The minmod limiter is applied to the
/// gradient to enforce monotonicity and suppress spurious oscillations
/// near discontinuities.
///
/// # Arguments
///
/// * `left_value`    — Conservative state at the left cell center.
/// * `right_value`   — Conservative state at the right cell center.
/// * `left_gradient` — Gradient of the conservative state at the left cell
///                     (5 components × 3 spatial directions).
/// * `right_gradient`— Gradient of the conservative state at the right cell
///                     (5 components × 3 spatial directions).
/// * `left_distance` — Distance vector from the left cell center to the face
///                     midpoint `[dx, dy, dz]`.
/// * `right_distance`— Distance vector from the right cell center to the face
///                     midpoint `[dx, dy, dz]`.
///
/// # Returns
///
/// A tuple `(left_face_state, right_face_state)` containing the
/// reconstructed conservative states at the face.
pub fn muscl_reconstruct(
    left_value: &[f64; 5],
    right_value: &[f64; 5],
    left_gradient: &[[f64; 3]; 5],
    right_gradient: &[[f64; 3]; 5],
    left_distance: &[f64; 3],
    right_distance: &[f64; 3],
) -> ([f64; 5], [f64; 5]) {
    let mut left_face = [0.0; 5];
    let mut right_face = [0.0; 5];

    for k in 0..5 {
        // Unlimited extrapolation from each side
        let delta_left = left_gradient[k][0] * left_distance[0]
            + left_gradient[k][1] * left_distance[1]
            + left_gradient[k][2] * left_distance[2];

        let delta_right = right_gradient[k][0] * right_distance[0]
            + right_gradient[k][1] * right_distance[1]
            + right_gradient[k][2] * right_distance[2];

        // Apply minmod limiter: limit the extrapolation by the jump
        // across the face to prevent overshoots
        let jump = right_value[k] - left_value[k];
        let limited_left = minmod(delta_left, jump);
        let limited_right = minmod(delta_right, jump);

        left_face[k] = left_value[k] + 0.5 * limited_left;
        right_face[k] = right_value[k] - 0.5 * limited_right;
    }

    (left_face, right_face)
}

/// Minmod limiter function.
///
/// Returns the value with the smallest magnitude if both arguments have
/// the same sign, otherwise returns zero.
///
/// ```text
/// minmod(a, b) = { a  if |a| < |b| and a·b > 0
///                 { b  if |b| < |a| and a·b > 0
///                 { 0  if a·b ≤ 0
/// ```
fn minmod(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else if a.abs() < b.abs() {
        a
    } else {
        b
    }
}

// ---------------------------------------------------------------------------
// Configuration types
// ---------------------------------------------------------------------------

/// Time-marching scheme for the density-based solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeMarching {
    /// First-order explicit Euler: `U^{n+1} = U^n + Δt · R(U^n)`.
    ExplicitEuler,
    /// First-order implicit Euler: `U^{n+1} = U^n + Δt · R(U^{n+1})`.
    ImplicitEuler,
    /// Classical fourth-order Runge-Kutta.
    RungeKutta4,
}

/// Spatial discretization scheme for inviscid fluxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpatialScheme {
    /// Roe approximate Riemann solver.
    Roe,
    /// AUSM (Advection Upstream Splitting Method).
    AUSM,
    /// Van Leer flux vector splitting.
    VanLeer,
}

/// Density-based solver configuration.
#[derive(Debug, Clone)]
pub struct DensityBasedConfig {
    /// Ratio of specific heats γ (1.4 for diatomic gases like air).
    pub gamma: f64,
    /// Specific gas constant R [J/(kg·K)] (287.058 for air).
    pub r_gas: f64,
    /// CFL number (0.5–1.0 for explicit schemes).
    pub cfl: f64,
    /// Maximum number of time iterations.
    pub max_iterations: usize,
    /// Convergence tolerance on the normalised residual drop.
    pub convergence_tolerance: f64,
    /// Time-marching scheme.
    pub time_marching: TimeMarching,
    /// Spatial discretization scheme for inviscid fluxes.
    pub spatial_scheme: SpatialScheme,
}

impl Default for DensityBasedConfig {
    fn default() -> Self {
        Self {
            gamma: 1.4,
            r_gas: 287.058,
            cfl: 0.8,
            max_iterations: 5000,
            convergence_tolerance: 1e-6,
            time_marching: TimeMarching::RungeKutta4,
            spatial_scheme: SpatialScheme::Roe,
        }
    }
}

// ---------------------------------------------------------------------------
// Residuals and result
// ---------------------------------------------------------------------------

/// Residuals for the five conservation equations.
#[derive(Debug, Clone, Default)]
pub struct DensityResiduals {
    /// Continuity equation residual (mass conservation).
    pub continuity: f64,
    /// X-momentum equation residual.
    pub momentum_x: f64,
    /// Y-momentum equation residual.
    pub momentum_y: f64,
    /// Z-momentum equation residual.
    pub momentum_z: f64,
    /// Energy equation residual.
    pub energy: f64,
}

impl DensityResiduals {
    /// Maximum residual across all equations.
    pub fn max(&self) -> f64 {
        self.continuity
            .max(self.momentum_x)
            .max(self.momentum_y)
            .max(self.momentum_z)
            .max(self.energy)
    }

    /// L2-norm of all residuals combined.
    pub fn l2_norm(&self) -> f64 {
        let sum_sq = self.continuity * self.continuity
            + self.momentum_x * self.momentum_x
            + self.momentum_y * self.momentum_y
            + self.momentum_z * self.momentum_z
            + self.energy * self.energy;
        sum_sq.sqrt()
    }
}

/// Final result of the density-based solver.
#[derive(Debug, Clone)]
pub struct DensityBasedResult {
    /// Number of iterations performed.
    pub iterations: usize,
    /// Whether the solver converged.
    pub converged: bool,
    /// Final residuals.
    pub final_residuals: DensityResiduals,
    /// Residual history at each iteration.
    pub residual_history: Vec<DensityResiduals>,
}

// ---------------------------------------------------------------------------
// Density-based solver
// ---------------------------------------------------------------------------

/// Density-based solver for compressible flow.
///
/// Solves the Euler/Navier-Stokes equations in conservative form using
/// a density-based approach suitable for transonic, supersonic, and
/// hypersonic flows (Ma > 0.3).
///
/// # Algorithm
///
/// 1. Initialize conservative variables from primitive conditions.
/// 2. Compute time step from CFL condition.
/// 3. Compute inviscid (and optionally viscous) fluxes at each face.
/// 4. Accumulate residuals for each cell.
/// 5. Update the solution using the selected time-marching scheme.
/// 6. Apply boundary conditions.
/// 7. Check convergence; if not converged, go to step 2.
///
/// # Author
///
/// Shiyuan
#[derive(Debug, Clone)]
pub struct DensityBasedSolver {
    /// Solver configuration.
    pub config: DensityBasedConfig,
    /// Conservative variable state.
    pub state: ConservativeState,
    /// Computational mesh.
    pub mesh: Mesh,
    /// Fluid properties.
    pub fluid: Fluid,
}

impl DensityBasedSolver {
    /// Create a new density-based solver with the given configuration, mesh,
    /// and fluid.
    ///
    /// The conservative state is initialised to zero; call
    /// [`initialize_from_primitive`](Self::initialize_from_primitive) to set
    /// initial conditions.
    pub fn new(config: DensityBasedConfig, mesh: Mesh, fluid: Fluid) -> Self {
        let n_cells = mesh.num_cells();
        Self {
            config,
            state: ConservativeState::new(n_cells),
            mesh,
            fluid,
        }
    }

    /// Run the density-based solver to convergence.
    ///
    /// Iterates the time-marching loop until either the convergence tolerance
    /// is met or the maximum number of iterations is reached.
    ///
    /// # Errors
    ///
    /// Returns [`DensitySolverError::NotConverged`] if the maximum number of
    /// iterations is exhausted without meeting the tolerance.
    /// Returns [`DensitySolverError::NegativeDensity`] or
    /// [`DensitySolverError::NegativePressure`] if an unphysical state is
    /// detected.
    pub fn solve(&mut self) -> Result<DensityBasedResult, DensitySolverError> {
        let mut residual_history: Vec<DensityResiduals> = Vec::new();
        let mut converged = false;
        let mut iter = 0;

        for _ in 0..self.config.max_iterations {
            // Check for unphysical states
            self.validate_state()?;

            // Compute time step
            let dt = self.compute_time_step();

            // Perform one time step
            self.step(dt)?;

            // Compute and record residuals
            let residuals = self.compute_residuals();
            residual_history.push(residuals.clone());
            iter += 1;

            if residuals.max() < self.config.convergence_tolerance {
                converged = true;
                break;
            }
        }

        let final_residuals = residual_history.last().cloned().unwrap_or_default();

        if converged {
            Ok(DensityBasedResult {
                iterations: iter,
                converged: true,
                final_residuals,
                residual_history,
            })
        } else {
            Err(DensitySolverError::NotConverged {
                iterations: iter,
                max_residual: final_residuals.max(),
            })
        }
    }

    /// Compute one time step using the configured time-marching scheme.
    ///
    /// # Arguments
    ///
    /// * `dt` — Time step size (typically from [`compute_time_step`](Self::compute_time_step)).
    fn step(&mut self, dt: f64) -> Result<(), DensitySolverError> {
        match self.config.time_marching {
            TimeMarching::ExplicitEuler => self.step_explicit_euler(dt),
            TimeMarching::ImplicitEuler => self.step_implicit_euler(dt),
            TimeMarching::RungeKutta4 => self.step_rk4(dt),
        }
    }

    /// Explicit Euler time step: `U^{n+1} = U^n + Δt · R(U^n)`.
    fn step_explicit_euler(&mut self, dt: f64) -> Result<(), DensitySolverError> {
        let n_cells = self.mesh.num_cells();
        let residuals = self.compute_cell_residuals();

        for i in 0..n_cells {
            let vol = self.mesh.cells[i].volume.max(1e-30);
            self.state.density[i] += dt * residuals[i][0] / vol;
            self.state.momentum_x[i] += dt * residuals[i][1] / vol;
            self.state.momentum_y[i] += dt * residuals[i][2] / vol;
            self.state.momentum_z[i] += dt * residuals[i][3] / vol;
            self.state.energy[i] += dt * residuals[i][4] / vol;
        }

        self.apply_boundary_conditions();
        Ok(())
    }

    /// Implicit Euler time step.
    ///
    /// For the implicit Euler scheme, the residual is linearized about the
    /// current state. In this implementation, a simplified approach is used
    /// where the flux Jacobian is approximated and the resulting linear
    /// system is solved iteratively. A single Newton-like iteration is
    /// performed per time step for efficiency.
    fn step_implicit_euler(&mut self, dt: f64) -> Result<(), DensitySolverError> {
        // Simplified implicit Euler: use explicit update as a base
        // and add a diagonal-dominant correction term.
        // A full implementation would assemble and solve the Jacobian system.
        let n_cells = self.mesh.num_cells();
        let residuals = self.compute_cell_residuals();

        for i in 0..n_cells {
            let vol = self.mesh.cells[i].volume.max(1e-30);
            // Diagonal approximation of the implicit Jacobian: ∂R/∂U ≈ -V/Δt
            // This gives a first-order implicit scheme with improved stability
            let factor = vol / (vol + dt * self.implicit_diagonal(i));
            self.state.density[i] += dt * residuals[i][0] * factor / vol;
            self.state.momentum_x[i] += dt * residuals[i][1] * factor / vol;
            self.state.momentum_y[i] += dt * residuals[i][2] * factor / vol;
            self.state.momentum_z[i] += dt * residuals[i][3] * factor / vol;
            self.state.energy[i] += dt * residuals[i][4] * factor / vol;
        }

        self.apply_boundary_conditions();
        Ok(())
    }

    /// Compute an approximate diagonal of the implicit Jacobian for cell `i`.
    ///
    /// This is a simplified estimate based on the spectral radius of the
    /// flux Jacobian: `|λ_max| * Σ|S_f|`, where the sum is over the faces
    /// of the cell.
    fn implicit_diagonal(&self, cell_index: usize) -> f64 {
        let gamma = self.config.gamma;
        let a = self.state.speed_of_sound(gamma, cell_index);
        let vel = self.state.velocity(cell_index);

        let mut spectral_radius = 0.0f64;
        let cell = &self.mesh.cells[cell_index];

        for &face_idx in &cell.face_indices {
            let face = &self.mesh.faces[face_idx];
            let area = face.area();
            let area_vector = face.area_vector;
            let vn = vel[0] * area_vector[0] + vel[1] * area_vector[1] + vel[2] * area_vector[2];
            let vn_abs = vn.abs() + a * area;
            spectral_radius += vn_abs;
        }

        spectral_radius
    }

    /// Classical fourth-order Runge-Kutta time step.
    ///
    /// The four-stage RK4 scheme provides fourth-order temporal accuracy:
    ///
    /// ```text
    /// U¹ = Uⁿ + (Δt/4) R(Uⁿ)
    /// U² = Uⁿ + (Δt/3) R(U¹)
    /// U³ = Uⁿ + (Δt/2) R(U²)
    /// U⁴ = Uⁿ + Δt R(U³)
    /// U^{n+1} = U⁴
    /// ```
    ///
    /// This is the standard TVD-RK4 scheme commonly used in compressible
    /// flow solvers.
    fn step_rk4(&mut self, dt: f64) -> Result<(), DensitySolverError> {
        let n_cells = self.mesh.num_cells();

        // Save initial state Uⁿ
        let u0 = self.state.clone();

        // Stage 1: U¹ = Uⁿ + (Δt/4) R(Uⁿ)
        let r1 = self.compute_cell_residuals();
        for i in 0..n_cells {
            let vol = self.mesh.cells[i].volume.max(1e-30);
            self.state.density[i] = u0.density[i] + 0.25 * dt * r1[i][0] / vol;
            self.state.momentum_x[i] = u0.momentum_x[i] + 0.25 * dt * r1[i][1] / vol;
            self.state.momentum_y[i] = u0.momentum_y[i] + 0.25 * dt * r1[i][2] / vol;
            self.state.momentum_z[i] = u0.momentum_z[i] + 0.25 * dt * r1[i][3] / vol;
            self.state.energy[i] = u0.energy[i] + 0.25 * dt * r1[i][4] / vol;
        }
        self.apply_boundary_conditions();

        // Stage 2: U² = Uⁿ + (Δt/3) R(U¹)
        let r2 = self.compute_cell_residuals();
        for i in 0..n_cells {
            let vol = self.mesh.cells[i].volume.max(1e-30);
            self.state.density[i] = u0.density[i] + (dt / 3.0) * r2[i][0] / vol;
            self.state.momentum_x[i] = u0.momentum_x[i] + (dt / 3.0) * r2[i][1] / vol;
            self.state.momentum_y[i] = u0.momentum_y[i] + (dt / 3.0) * r2[i][2] / vol;
            self.state.momentum_z[i] = u0.momentum_z[i] + (dt / 3.0) * r2[i][3] / vol;
            self.state.energy[i] = u0.energy[i] + (dt / 3.0) * r2[i][4] / vol;
        }
        self.apply_boundary_conditions();

        // Stage 3: U³ = Uⁿ + (Δt/2) R(U²)
        let r3 = self.compute_cell_residuals();
        for i in 0..n_cells {
            let vol = self.mesh.cells[i].volume.max(1e-30);
            self.state.density[i] = u0.density[i] + 0.5 * dt * r3[i][0] / vol;
            self.state.momentum_x[i] = u0.momentum_x[i] + 0.5 * dt * r3[i][1] / vol;
            self.state.momentum_y[i] = u0.momentum_y[i] + 0.5 * dt * r3[i][2] / vol;
            self.state.momentum_z[i] = u0.momentum_z[i] + 0.5 * dt * r3[i][3] / vol;
            self.state.energy[i] = u0.energy[i] + 0.5 * dt * r3[i][4] / vol;
        }
        self.apply_boundary_conditions();

        // Stage 4: U⁴ = Uⁿ + Δt R(U³)
        let r4 = self.compute_cell_residuals();
        for i in 0..n_cells {
            let vol = self.mesh.cells[i].volume.max(1e-30);
            self.state.density[i] = u0.density[i] + dt * r4[i][0] / vol;
            self.state.momentum_x[i] = u0.momentum_x[i] + dt * r4[i][1] / vol;
            self.state.momentum_y[i] = u0.momentum_y[i] + dt * r4[i][2] / vol;
            self.state.momentum_z[i] = u0.momentum_z[i] + dt * r4[i][3] / vol;
            self.state.energy[i] = u0.energy[i] + dt * r4[i][4] / vol;
        }
        self.apply_boundary_conditions();

        Ok(())
    }

    /// Compute the local time step based on the CFL condition.
    ///
    /// For each cell, the maximum wave speed is:
    ///
    /// ```text
    /// |λ_max| = |V_n| + a
    /// ```
    ///
    /// The local time step is:
    ///
    /// ```text
    /// Δt_i = CFL · V_i / Σ_f (|V_n| + a) |S_f|
    /// ```
    ///
    /// For steady-state simulations, local time stepping accelerates
    /// convergence by allowing each cell to advance at its own maximum
    /// stable time step.
    pub fn compute_time_step(&self) -> f64 {
        let gamma = self.config.gamma;
        let cfl = self.config.cfl;
        let n_cells = self.mesh.num_cells();

        let mut dt_min = f64::MAX;

        for i in 0..n_cells {
            let a = self.state.speed_of_sound(gamma, i);
            let vel = self.state.velocity(i);
            let vol = self.mesh.cells[i].volume;

            if vol < 1e-30 {
                continue;
            }

            let mut wave_speed_sum = 0.0f64;
            let cell = &self.mesh.cells[i];

            for &face_idx in &cell.face_indices {
                let face = &self.mesh.faces[face_idx];
                let area_vector = face.area_vector;
                let vn = vel[0] * area_vector[0] + vel[1] * area_vector[1] + vel[2] * area_vector[2];
                let area = face.area();
                wave_speed_sum += vn.abs() + a * area;
            }

            if wave_speed_sum > 1e-30 {
                let dt_local = cfl * vol / wave_speed_sum;
                dt_min = dt_min.min(dt_local);
            }
        }

        if dt_min == f64::MAX { 1e-10 } else { dt_min }
    }

    /// Compute the global residuals (L2-norm over all cells).
    ///
    /// Returns the L2-norm of the cell residuals for each conservation
    /// equation, normalised by the number of cells.
    fn compute_residuals(&self) -> DensityResiduals {
        let cell_residuals = self.compute_cell_residuals();
        let n = self.mesh.num_cells() as f64;

        let mut res = DensityResiduals::default();
        for r in &cell_residuals {
            res.continuity += r[0] * r[0];
            res.momentum_x += r[1] * r[1];
            res.momentum_y += r[2] * r[2];
            res.momentum_z += r[3] * r[3];
            res.energy += r[4] * r[4];
        }

        let scale = n.max(1.0).sqrt();
        res.continuity = res.continuity.sqrt() / scale;
        res.momentum_x = res.momentum_x.sqrt() / scale;
        res.momentum_y = res.momentum_y.sqrt() / scale;
        res.momentum_z = res.momentum_z.sqrt() / scale;
        res.energy = res.energy.sqrt() / scale;

        res
    }

    /// Compute the per-cell residuals (net flux into each cell).
    ///
    /// The residual for cell `i` is:
    ///
    /// ```text
    /// R_i = -Σ_f F_f · S_f
    /// ```
    ///
    /// where the sum is over all faces of the cell and `F_f` is the
    /// numerical flux at face `f`.
    fn compute_cell_residuals(&self) -> Vec<[f64; 5]> {
        let n_cells = self.mesh.num_cells();
        let mut residuals = vec![[0.0f64; 5]; n_cells];

        let inviscid_fluxes = self.compute_inviscid_fluxes();

        // Each face flux contributes to owner and neighbor cells.
        for face in &self.mesh.faces {
            let flux = &inviscid_fluxes[face.index];
            let owner = face.owner;

            // Owner cell: flux is subtracted (outward normal convention)
            for k in 0..5 {
                residuals[owner][k] -= flux[k];
            }

            // Neighbor cell: flux is added
            if let Some(neighbor) = face.neighbor {
                for k in 0..5 {
                    residuals[neighbor][k] += flux[k];
                }
            }
        }

        // Add viscous fluxes if applicable
        let viscous_fluxes = self.compute_viscous_fluxes();
        for face in &self.mesh.faces {
            let vflux = &viscous_fluxes[face.index];
            let owner = face.owner;

            for k in 0..5 {
                residuals[owner][k] -= vflux[k];
            }

            if let Some(neighbor) = face.neighbor {
                for k in 0..5 {
                    residuals[neighbor][k] += vflux[k];
                }
            }
        }

        residuals
    }

    /// Initialize the conservative state from primitive variables.
    ///
    /// Sets all cells to a uniform state defined by pressure, temperature,
    /// and velocity. The density is computed from the ideal gas equation
    /// of state: `ρ = p / (R T)`.
    ///
    /// # Arguments
    ///
    /// * `pressure`     — Pressure [Pa].
    /// * `temperature`  — Temperature [K].
    /// * `velocity`     — Velocity vector `[u, v, w]` [m/s].
    pub fn initialize_from_primitive(
        &mut self,
        pressure: f64,
        temperature: f64,
        velocity: [f64; 3],
    ) {
        let gamma = self.config.gamma;
        let r_gas = self.config.r_gas;

        let rho = pressure / (r_gas * temperature);
        let kinetic = 0.5 * (velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2]);
        let internal_energy = pressure / ((gamma - 1.0) * rho);
        let total_energy = internal_energy + kinetic;

        let n_cells = self.mesh.num_cells();
        for i in 0..n_cells {
            self.state.density[i] = rho;
            self.state.momentum_x[i] = rho * velocity[0];
            self.state.momentum_y[i] = rho * velocity[1];
            self.state.momentum_z[i] = rho * velocity[2];
            self.state.energy[i] = rho * total_energy;
        }
    }

    /// Apply boundary conditions.
    ///
    /// Iterates over all boundary patches and applies the appropriate
    /// boundary condition type to the ghost cell state. The boundary
    /// face flux computation uses these ghost states.
    fn apply_boundary_conditions(&mut self) {
        let gamma = self.config.gamma;

        for patch in &self.mesh.boundary_patches {
            for &face_idx in &patch.face_indices {
                let face = &self.mesh.faces[face_idx];
                let owner = face.owner;

                match patch.bc_type {
                    crate::mesh::BoundaryType::Wall => {
                        // No-slip wall: zero velocity, adiabatic
                        let p = self.state.pressure(gamma, owner);
                        let rho_e = p / (gamma - 1.0); // zero kinetic energy
                        self.state.momentum_x[owner] = 0.0;
                        self.state.momentum_y[owner] = 0.0;
                        self.state.momentum_z[owner] = 0.0;
                        self.state.energy[owner] = rho_e;
                    }
                    crate::mesh::BoundaryType::VelocityInlet => {
                        // Fixed velocity inlet: maintain initial state
                        // (In a full implementation, this would set the state
                        // from user-specified inlet conditions.)
                    }
                    crate::mesh::BoundaryType::PressureOutlet => {
                        // Pressure outlet: extrapolate density and velocity,
                        // fix pressure to ambient
                        // (Simplified: copy interior state)
                    }
                    crate::mesh::BoundaryType::Symmetry => {
                        // Symmetry plane: zero normal velocity component
                        let area_vector = face.area_vector;
                        let area = face.area();
                        if area > 1e-30 {
                            let nx = area_vector[0] / area;
                            let ny = area_vector[1] / area;
                            let nz = area_vector[2] / area;
                            let vel = self.state.velocity(owner);
                            let vn = vel[0] * nx + vel[1] * ny + vel[2] * nz;
                            let rho = self.state.density[owner];
                            self.state.momentum_x[owner] = rho * (vel[0] - vn * nx);
                            self.state.momentum_y[owner] = rho * (vel[1] - vn * ny);
                            self.state.momentum_z[owner] = rho * (vel[2] - vn * nz);
                            // Recompute energy with modified velocity
                            let vel_new = self.state.velocity(owner);
                            let ke = 0.5 * (vel_new[0] * vel_new[0] + vel_new[1] * vel_new[1] + vel_new[2] * vel_new[2]);
                            let p = self.state.pressure(gamma, owner);
                            self.state.energy[owner] = p / (gamma - 1.0) + rho * ke;
                        }
                    }
                    crate::mesh::BoundaryType::Empty => {
                        // Empty boundary: no flux contribution
                    }
                    crate::mesh::BoundaryType::Periodic
                    | crate::mesh::BoundaryType::Outflow
                    | crate::mesh::BoundaryType::FarField => {
                        // Periodic, outflow, and far-field boundaries:
                        // simplified treatment — copy interior state.
                        // A full implementation would apply the specific
                        // boundary condition for each type.
                    }
                }
            }
        }
    }

    /// Compute inviscid fluxes at all mesh faces.
    ///
    /// For internal faces, the Roe approximate Riemann solver (or the
    /// selected spatial scheme) is used with MUSCL reconstruction for
    /// second-order accuracy. For boundary faces, the flux is computed
    /// from the interior state and the boundary condition.
    fn compute_inviscid_fluxes(&self) -> Vec<[f64; 5]> {
        let n_faces = self.mesh.num_faces();
        let gamma = self.config.gamma;
        let mut fluxes = vec![[0.0f64; 5]; n_faces];

        // Compute cell gradients for MUSCL reconstruction
        let gradients = self.compute_cell_gradients();

        for face in &self.mesh.faces {
            let area_vector = face.area_vector;
            let normal: [f64; 3] = area_vector;

            let owner = face.owner;

            if let Some(neighbor) = face.neighbor {
                // Internal face: use MUSCL reconstruction + Roe flux
                let left_value = self.state.as_array(owner);
                let right_value = self.state.as_array(neighbor);

                // Distance vectors from cell centers to face midpoint
                let face_center = face.center;
                let owner_center = self.mesh.cells[owner].center;
                let neighbor_center = self.mesh.cells[neighbor].center;

                let left_distance: [f64; 3] = [
                    face_center[0] - owner_center[0],
                    face_center[1] - owner_center[1],
                    face_center[2] - owner_center[2],
                ];
                let right_distance: [f64; 3] = [
                    face_center[0] - neighbor_center[0],
                    face_center[1] - neighbor_center[1],
                    face_center[2] - neighbor_center[2],
                ];

                let (left_face, right_face) = muscl_reconstruct(
                    &left_value,
                    &right_value,
                    &gradients[owner],
                    &gradients[neighbor],
                    &left_distance,
                    &right_distance,
                );

                // Ensure reconstructed states are physically valid
                let left_face = enforce_positive_density(&left_face);
                let right_face = enforce_positive_density(&right_face);

                fluxes[face.index] = match self.config.spatial_scheme {
                    SpatialScheme::Roe => roe_flux(&left_face, &right_face, &normal, gamma),
                    SpatialScheme::AUSM => ausm_flux(&left_face, &right_face, &normal, gamma),
                    SpatialScheme::VanLeer => van_leer_flux(&left_face, &right_face, &normal, gamma),
                };
            } else {
                // Boundary face: use interior state for both sides
                let interior_state = self.state.as_array(owner);
                fluxes[face.index] = match self.config.spatial_scheme {
                    SpatialScheme::Roe => roe_flux(&interior_state, &interior_state, &normal, gamma),
                    SpatialScheme::AUSM => ausm_flux(&interior_state, &interior_state, &normal, gamma),
                    SpatialScheme::VanLeer => van_leer_flux(&interior_state, &interior_state, &normal, gamma),
                };
            }
        }

        fluxes
    }

    /// Compute viscous fluxes at all mesh faces (for Navier-Stokes).
    ///
    /// The viscous flux includes contributions from:
    /// - Momentum diffusion (stress tensor)
    /// - Heat conduction (Fourier's law)
    ///
    /// Currently returns zero fluxes as a placeholder for a full
    /// Navier-Stokes implementation.
    fn compute_viscous_fluxes(&self) -> Vec<[f64; 5]> {
        let n_faces = self.mesh.num_faces();
        let fluxes = vec![[0.0f64; 5]; n_faces];

        // Full viscous flux computation would require:
        // 1. Velocity gradients at face centers
        // 2. Temperature gradients at face centers
        // 3. Stress tensor: τ_ij = μ (∂u_i/∂x_j + ∂u_j/∂x_i - 2/3 δ_ij ∇·u)
        // 4. Heat flux: q_j = -k ∂T/∂x_j
        //
        // For now, return zero viscous fluxes (Euler equations only).
        // The viscous terms can be activated by implementing the gradient
        // computation and stress tensor evaluation.

        fluxes
    }

    /// Compute cell-centered gradients using the Green-Gauss method.
    ///
    /// The gradient of each conservative variable is computed as:
    ///
    /// ```text
    /// ∇φ_i = (1/V_i) Σ_f φ_f S_f
    /// ```
    ///
    /// where `φ_f` is the face-interpolated value and `S_f` is the face
    /// area vector.
    fn compute_cell_gradients(&self) -> Vec<[[f64; 3]; 5]> {
        let n_cells = self.mesh.num_cells();
        let mut grads = vec![[[0.0f64; 3]; 5]; n_cells];

        for cell in &self.mesh.cells {
            let i = cell.index;
            let vol = cell.volume;
            if vol < 1e-30 {
                continue;
            }

            for &face_idx in &cell.face_indices {
                let face = &self.mesh.faces[face_idx];
                let area_vector = face.area_vector;
                let is_owner = face.owner == i;

                // Face-interpolated conservative state
                let face_state = if is_owner && face.neighbor.is_some() {
                    let nb = face.neighbor.unwrap();
                    let left = self.state.as_array(i);
                    let right = self.state.as_array(nb);
                    let mut avg = [0.0; 5];
                    for k in 0..5 {
                        avg[k] = 0.5 * (left[k] + right[k]);
                    }
                    avg
                } else if is_owner {
                    self.state.as_array(i)
                } else if face.neighbor.is_some() {
                    self.state.as_array(face.neighbor.unwrap())
                } else {
                    self.state.as_array(i)
                };

                let sign = if is_owner { 1.0 } else { -1.0 };

                for k in 0..5 {
                    for d in 0..3 {
                        grads[i][k][d] += sign * face_state[k] * area_vector[d] / vol;
                    }
                }
            }
        }

        grads
    }

    /// Validate the physical state (check for negative density and pressure).
    fn validate_state(&self) -> Result<(), DensitySolverError> {
        let gamma = self.config.gamma;
        let n_cells = self.mesh.num_cells();

        for i in 0..n_cells {
            if self.state.density[i] <= 0.0 {
                return Err(DensitySolverError::NegativeDensity {
                    cell_index: i,
                    density: self.state.density[i],
                });
            }

            let p = self.state.pressure(gamma, i);
            if p < 0.0 {
                return Err(DensitySolverError::NegativePressure {
                    cell_index: i,
                    pressure: p,
                });
            }
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// AUSM flux
// ---------------------------------------------------------------------------

/// AUSM (Advection Upstream Splitting Method) flux computation.
///
/// AUSM separates the convective and pressure fluxes, providing
/// low-dissipation and shock-capturing capabilities. It is particularly
/// effective for low-Mach and hypersonic flows.
pub fn ausm_flux(
    left_state: &[f64; 5],
    right_state: &[f64; 5],
    normal: &[f64; 3],
    gamma: f64,
) -> [f64; 5] {
    let rho_l = left_state[0].max(1e-30);
    let u_l = left_state[1] / rho_l;
    let v_l = left_state[2] / rho_l;
    let w_l = left_state[3] / rho_l;
    let ke_l = 0.5 * (u_l * u_l + v_l * v_l + w_l * w_l);
    let p_l = (gamma - 1.0) * (left_state[4] - rho_l * ke_l);
    let a_l = (gamma * p_l.max(0.0) / rho_l).sqrt();

    let rho_r = right_state[0].max(1e-30);
    let u_r = right_state[1] / rho_r;
    let v_r = right_state[2] / rho_r;
    let w_r = right_state[3] / rho_r;
    let ke_r = 0.5 * (u_r * u_r + v_r * v_r + w_r * w_r);
    let p_r = (gamma - 1.0) * (right_state[4] - rho_r * ke_r);
    let a_r = (gamma * p_r.max(0.0) / rho_r).sqrt();

    // Normal magnitude
    let n_sq = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    let n_mag = n_sq.sqrt().max(1e-30);
    let nx = normal[0] / n_mag;
    let ny = normal[1] / n_mag;
    let nz = normal[2] / n_mag;

    // Reference speed of sound
    let a_m = 0.5 * (a_l + a_r);

    // Mach numbers
    let vn_l = u_l * nx + v_l * ny + w_l * nz;
    let vn_r = u_r * nx + v_r * ny + w_r * nz;
    let ma_l = vn_l / a_m;
    let ma_r = vn_r / a_m;

    // Split Mach numbers (AUSM+ scheme)
    let ma_plus_l = ausm_mach_plus(ma_l);
    let ma_minus_r = ausm_mach_minus(ma_r);

    let ma_face = ma_plus_l + ma_minus_r;

    // Split pressure
    let p_plus_l = ausm_pressure_plus(ma_l);
    let p_minus_r = ausm_pressure_minus(ma_r);
    let p_face = p_plus_l * p_l + p_minus_r * p_r;

    // Mass flux
    let mass_flux = if ma_face >= 0.0 {
        a_m * ma_face * rho_l
    } else {
        a_m * ma_face * rho_r
    };

    // Convective flux
    let h_l = (left_state[4] + p_l) / rho_l;
    let h_r = (right_state[4] + p_r) / rho_r;

    let flux_conv = if mass_flux >= 0.0 {
        [
            mass_flux,
            mass_flux * u_l,
            mass_flux * v_l,
            mass_flux * w_l,
            mass_flux * h_l,
        ]
    } else {
        [
            mass_flux,
            mass_flux * u_r,
            mass_flux * v_r,
            mass_flux * w_r,
            mass_flux * h_r,
        ]
    };

    // Pressure flux
    let flux_pres = [
        0.0,
        p_face * nx,
        p_face * ny,
        p_face * nz,
        0.0,
    ];

    // Total flux (scale by normal magnitude)
    [
        (flux_conv[0] + flux_pres[0]) * n_mag,
        (flux_conv[1] + flux_pres[1]) * n_mag,
        (flux_conv[2] + flux_pres[2]) * n_mag,
        (flux_conv[3] + flux_pres[3]) * n_mag,
        (flux_conv[4] + flux_pres[4]) * n_mag,
    ]
}

/// AUSM+ positive Mach number split function.
fn ausm_mach_plus(ma: f64) -> f64 {
    if ma >= 1.0 {
        ma
    } else if ma <= -1.0 {
        0.0
    } else {
        0.25 * (ma + 1.0) * (ma + 1.0)
    }
}

/// AUSM+ negative Mach number split function.
fn ausm_mach_minus(ma: f64) -> f64 {
    if ma >= 1.0 {
        0.0
    } else if ma <= -1.0 {
        ma
    } else {
        -0.25 * (ma - 1.0) * (ma - 1.0)
    }
}

/// AUSM+ positive pressure split function.
fn ausm_pressure_plus(ma: f64) -> f64 {
    if ma >= 1.0 {
        1.0
    } else if ma <= -1.0 {
        0.0
    } else {
        0.25 * (ma + 1.0) * (ma + 1.0) * (2.0 - ma)
    }
}

/// AUSM+ negative pressure split function.
fn ausm_pressure_minus(ma: f64) -> f64 {
    if ma >= 1.0 {
        0.0
    } else if ma <= -1.0 {
        1.0
    } else {
        0.25 * (ma - 1.0) * (ma - 1.0) * (2.0 + ma)
    }
}

// ---------------------------------------------------------------------------
// Van Leer flux
// ---------------------------------------------------------------------------

/// Van Leer flux vector splitting.
///
/// Splits the flux into upstream and downstream contributions based on
/// the local Mach number. Provides smooth transition at sonic points
/// and is entropy-satisfying.
fn van_leer_flux(
    left_state: &[f64; 5],
    right_state: &[f64; 5],
    normal: &[f64; 3],
    gamma: f64,
) -> [f64; 5] {
    let rho_l = left_state[0].max(1e-30);
    let u_l = left_state[1] / rho_l;
    let v_l = left_state[2] / rho_l;
    let w_l = left_state[3] / rho_l;
    let ke_l = 0.5 * (u_l * u_l + v_l * v_l + w_l * w_l);
    let p_l = (gamma - 1.0) * (left_state[4] - rho_l * ke_l);
    let a_l = (gamma * p_l.max(0.0) / rho_l).sqrt();

    let rho_r = right_state[0].max(1e-30);
    let u_r = right_state[1] / rho_r;
    let v_r = right_state[2] / rho_r;
    let w_r = right_state[3] / rho_r;
    let ke_r = 0.5 * (u_r * u_r + v_r * v_r + w_r * w_r);
    let p_r = (gamma - 1.0) * (right_state[4] - rho_r * ke_r);
    let a_r = (gamma * p_r.max(0.0) / rho_r).sqrt();

    // Normal magnitude
    let n_sq = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    let n_mag = n_sq.sqrt().max(1e-30);
    let nx = normal[0] / n_mag;
    let ny = normal[1] / n_mag;
    let nz = normal[2] / n_mag;

    // Normal Mach numbers
    let vn_l = u_l * nx + v_l * ny + w_l * nz;
    let vn_r = u_r * nx + v_r * ny + w_r * nz;
    let ma_l = vn_l / a_l;
    let ma_r = vn_r / a_r;

    // Left flux (supersonic: full flux; subsonic: Van Leer split)
    let f_l = if ma_l >= 1.0 {
        euler_flux(left_state, normal, gamma)
    } else if ma_l <= -1.0 {
        [0.0; 5]
    } else {
        van_leer_positive_flux(rho_l, u_l, v_l, w_l, p_l, a_l, nx, ny, nz, gamma, n_mag)
    };

    // Right flux
    let f_r = if ma_r >= 1.0 {
        [0.0; 5]
    } else if ma_r <= -1.0 {
        euler_flux(right_state, normal, gamma)
    } else {
        van_leer_negative_flux(rho_r, u_r, v_r, w_r, p_r, a_r, nx, ny, nz, gamma, n_mag)
    };

    let mut flux = [0.0; 5];
    for k in 0..5 {
        flux[k] = f_l[k] + f_r[k];
    }
    flux
}

/// Van Leer positive (supersonic) flux contribution.
///
/// Uses the Van Leer flux-vector splitting with the Hänel modification
/// for the energy component. For subsonic flow (|M| < 1), the positive
/// split flux is:
///   f1+ = (ρa/4)(M+1)²
///   f2+ = f1+ · [u + a(2−M)/γ · nx]
///   f3+ = f1+ · [v + a(2−M)/γ · ny]
///   f4+ = f1+ · [w + a(2−M)/γ · nz]
///   f5+ = f1+ · H   (Hänel: mass flux × total enthalpy)
fn van_leer_positive_flux(
    rho: f64, u: f64, v: f64, w: f64, p: f64, a: f64,
    nx: f64, ny: f64, nz: f64, gamma: f64, n_mag: f64,
) -> [f64; 5] {
    let vn = u * nx + v * ny + w * nz;
    let ma = vn / a;

    let coeff = rho * a * 0.25 * (ma + 1.0) * (ma + 1.0);
    let h_total = gamma / (gamma - 1.0) * p / rho + 0.5 * (u * u + v * v + w * w);
    let a_coeff = a * (2.0 - ma) / gamma;

    [
        coeff * n_mag,
        coeff * (u + a_coeff * nx) * n_mag,
        coeff * (v + a_coeff * ny) * n_mag,
        coeff * (w + a_coeff * nz) * n_mag,
        coeff * h_total * n_mag,
    ]
}

/// Van Leer negative (subsonic) flux contribution.
///
/// Uses the Van Leer flux-vector splitting with the Hänel modification
/// for the energy component. For subsonic flow (|M| < 1), the negative
/// split flux is:
///   f1- = -(ρa/4)(M-1)²
///   f2- = f1- · [u - a(2+M)/γ · nx]
///   f3- = f1- · [v - a(2+M)/γ · ny]
///   f4- = f1- · [w - a(2+M)/γ · nz]
///   f5- = f1- · H   (Hänel: mass flux × total enthalpy)
fn van_leer_negative_flux(
    rho: f64, u: f64, v: f64, w: f64, p: f64, a: f64,
    nx: f64, ny: f64, nz: f64, gamma: f64, n_mag: f64,
) -> [f64; 5] {
    let vn = u * nx + v * ny + w * nz;
    let ma = vn / a;

    let coeff = -rho * a * 0.25 * (ma - 1.0) * (ma - 1.0);
    let h_total = gamma / (gamma - 1.0) * p / rho + 0.5 * (u * u + v * v + w * w);
    let a_coeff = a * (2.0 + ma) / gamma;

    [
        coeff * n_mag,
        coeff * (u - a_coeff * nx) * n_mag,
        coeff * (v - a_coeff * ny) * n_mag,
        coeff * (w - a_coeff * nz) * n_mag,
        coeff * h_total * n_mag,
    ]
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// Enforce positive density in a reconstructed state.
///
/// If the density in the reconstructed state is negative or zero,
/// fall back to the cell-center value to prevent unphysical states.
fn enforce_positive_density(state: &[f64; 5]) -> [f64; 5] {
    if state[0] <= 0.0 {
        // Fall back to a small positive density
        let mut fixed = *state;
        fixed[0] = 1e-10;
        fixed
    } else {
        *state
    }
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
    fn test_conservative_state_new() {
        let state = ConservativeState::new(10);
        assert_eq!(state.density.len(), 10);
        assert_eq!(state.momentum_x.len(), 10);
        assert_eq!(state.momentum_y.len(), 10);
        assert_eq!(state.momentum_z.len(), 10);
        assert_eq!(state.energy.len(), 10);
        assert!(state.density.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_conservative_state_pressure() {
        let mut state = ConservativeState::new(1);
        let gamma = 1.4;
        let rho = 1.225; // air density at sea level
        let u = 100.0;
        let v = 0.0;
        let w = 0.0;
        let p = 101325.0;

        let ke = 0.5 * (u * u + v * v + w * w);
        let rho_e = p / (gamma - 1.0) + rho * ke;

        state.density[0] = rho;
        state.momentum_x[0] = rho * u;
        state.momentum_y[0] = rho * v;
        state.momentum_z[0] = rho * w;
        state.energy[0] = rho_e;

        let computed_p = state.pressure(gamma, 0);
        assert!(
            (computed_p - p).abs() < 1e-6,
            "pressure = {computed_p}, expected {p}"
        );
    }

    #[test]
    fn test_conservative_state_velocity() {
        let mut state = ConservativeState::new(1);
        let rho = 1.225;
        let u = 50.0;
        let v = 30.0;
        let w = 10.0;

        state.density[0] = rho;
        state.momentum_x[0] = rho * u;
        state.momentum_y[0] = rho * v;
        state.momentum_z[0] = rho * w;

        let vel = state.velocity(0);
        assert!((vel[0] - u).abs() < 1e-10);
        assert!((vel[1] - v).abs() < 1e-10);
        assert!((vel[2] - w).abs() < 1e-10);
    }

    #[test]
    fn test_conservative_state_temperature() {
        let mut state = ConservativeState::new(1);
        let gamma = 1.4;
        let r_gas = 287.058;
        let rho = 1.225;
        let p = 101325.0;
        let u = 0.0;
        let v = 0.0;
        let w = 0.0;

        let ke = 0.5 * (u * u + v * v + w * w);
        let rho_e = p / (gamma - 1.0) + rho * ke;

        state.density[0] = rho;
        state.momentum_x[0] = rho * u;
        state.momentum_y[0] = rho * v;
        state.momentum_z[0] = rho * w;
        state.energy[0] = rho_e;

        let t = state.temperature(gamma, r_gas, 0);
        let expected_t = p / (rho * r_gas);
        assert!(
            (t - expected_t).abs() < 1e-6,
            "temperature = {t}, expected {expected_t}"
        );
    }

    #[test]
    fn test_conservative_state_mach_number() {
        let mut state = ConservativeState::new(1);
        let gamma: f64 = 1.4;
        let rho: f64 = 1.225;
        let p: f64 = 101325.0;
        let a = (gamma * p / rho).sqrt();
        let u = 0.5 * a; // Ma = 0.5
        let v = 0.0;
        let w = 0.0;

        let ke = 0.5 * (u * u + v * v + w * w);
        let rho_e = p / (gamma - 1.0) + rho * ke;

        state.density[0] = rho;
        state.momentum_x[0] = rho * u;
        state.momentum_y[0] = rho * v;
        state.momentum_z[0] = rho * w;
        state.energy[0] = rho_e;

        let ma = state.mach_number(gamma, 0);
        assert!(
            (ma - 0.5).abs() < 1e-10,
            "Mach number = {ma}, expected 0.5"
        );
    }

    #[test]
    fn test_conservative_state_speed_of_sound() {
        let mut state = ConservativeState::new(1);
        let gamma = 1.4;
        let rho = 1.225;
        let p = 101325.0;

        let ke = 0.0;
        let rho_e = p / (gamma - 1.0) + rho * ke;

        state.density[0] = rho;
        state.momentum_x[0] = 0.0;
        state.momentum_y[0] = 0.0;
        state.momentum_z[0] = 0.0;
        state.energy[0] = rho_e;

        let a = state.speed_of_sound(gamma, 0);
        let expected_a = (gamma * p / rho).sqrt();
        assert!(
            (a - expected_a).abs() < 1e-6,
            "speed of sound = {a}, expected {expected_a}"
        );
    }

    #[test]
    fn test_euler_flux_uniform_flow() {
        // Uniform flow: flux should be consistent
        let gamma = 1.4;
        let rho = 1.225;
        let u = 100.0;
        let v = 0.0;
        let w = 0.0;
        let p = 101325.0;
        let ke = 0.5 * (u * u + v * v + w * w);
        let rho_e = p / (gamma - 1.0) + rho * ke;

        let state = [rho, rho * u, rho * v, rho * w, rho_e];
        let normal = [1.0, 0.0, 0.0]; // x-direction

        let flux = euler_flux(&state, &normal, gamma);

        // Mass flux: ρu
        assert!((flux[0] - rho * u).abs() < 1e-6, "mass flux = {}", flux[0]);
        // x-momentum flux: ρu² + p
        assert!(
            (flux[1] - (rho * u * u + p)).abs() < 1e-3,
            "x-momentum flux = {}",
            flux[1]
        );
        // Energy flux: (ρE + p)u
        assert!(
            (flux[4] - (rho_e + p) * u).abs() < 1e-3,
            "energy flux = {}",
            flux[4]
        );
    }

    #[test]
    fn test_roe_flux_uniform_state() {
        // For identical left and right states, Roe flux should equal Euler flux
        let gamma = 1.4;
        let rho = 1.225;
        let u = 100.0;
        let v = 0.0;
        let w = 0.0;
        let p = 101325.0;
        let ke = 0.5 * (u * u + v * v + w * w);
        let rho_e = p / (gamma - 1.0) + rho * ke;

        let state = [rho, rho * u, rho * v, rho * w, rho_e];
        let normal = [1.0, 0.0, 0.0];

        let roe = roe_flux(&state, &state, &normal, gamma);
        let euler = euler_flux(&state, &normal, gamma);

        for k in 0..5 {
            assert!(
                (roe[k] - euler[k]).abs() < 1e-6,
                "Roe flux [{k}] = {}, Euler flux [{k}] = {}",
                roe[k],
                euler[k]
            );
        }
    }

    #[test]
    fn test_roe_flux_shock_tube() {
        // Sod shock tube initial conditions
        let gamma = 1.4;

        // Left state: high pressure
        let rho_l = 1.0;
        let p_l = 1.0;
        let rho_e_l = p_l / (gamma - 1.0);
        let left = [rho_l, 0.0, 0.0, 0.0, rho_e_l];

        // Right state: low pressure
        let rho_r = 0.125;
        let p_r = 0.1;
        let rho_e_r = p_r / (gamma - 1.0);
        let right = [rho_r, 0.0, 0.0, 0.0, rho_e_r];

        let normal = [1.0, 0.0, 0.0];
        let flux = roe_flux(&left, &right, &normal, gamma);

        // Flux should be finite and positive for mass
        assert!(flux[0].is_finite(), "mass flux is not finite");
        assert!(flux[1].is_finite(), "momentum flux is not finite");
        assert!(flux[4].is_finite(), "energy flux is not finite");
    }

    #[test]
    fn test_entropy_fix() {
        // For |λ| >> ε, entropy fix should return |λ|
        assert!((entropy_fix(10.0, 0.1) - 10.0).abs() < 1e-10);
        assert!((entropy_fix(-10.0, 0.1) - 10.0).abs() < 1e-10);

        // For |λ| < ε, entropy fix should smooth
        let fixed = entropy_fix(0.01, 0.1);
        assert!(fixed > 0.0);
        assert!(fixed < 0.1); // should be less than ε
    }

    #[test]
    fn test_minmod() {
        assert!((minmod(1.0, 2.0) - 1.0).abs() < 1e-10);
        assert!((minmod(-1.0, -2.0) - (-1.0)).abs() < 1e-10);
        assert!((minmod(1.0, -2.0)).abs() < 1e-10);
        assert!((minmod(-1.0, 2.0)).abs() < 1e-10);
        assert!((minmod(0.0, 1.0)).abs() < 1e-10);
    }

    #[test]
    fn test_muscl_reconstruct() {
        let left = [1.0, 0.0, 0.0, 0.0, 2.5];
        let right = [0.5, 0.0, 0.0, 0.0, 1.5];

        // Zero gradients → no reconstruction
        let zero_grad = [[0.0; 3]; 5];
        let dist_l = [0.5, 0.0, 0.0];
        let dist_r = [-0.5, 0.0, 0.0];

        let (face_l, face_r) = muscl_reconstruct(
            &left, &right, &zero_grad, &zero_grad, &dist_l, &dist_r,
        );

        // With zero gradients, the minmod limiter returns zero,
        // so face values should equal cell-center values
        for k in 0..5 {
            assert!(
                (face_l[k] - left[k]).abs() < 1e-10,
                "left face[{k}] = {}, expected {}",
                face_l[k],
                left[k]
            );
            assert!(
                (face_r[k] - right[k]).abs() < 1e-10,
                "right face[{k}] = {}, expected {}",
                face_r[k],
                right[k]
            );
        }
    }

    #[test]
    fn test_density_based_config_default() {
        let config = DensityBasedConfig::default();
        assert!((config.gamma - 1.4).abs() < 1e-10);
        assert!((config.r_gas - 287.058).abs() < 1e-10);
        assert!((config.cfl - 0.8).abs() < 1e-10);
        assert_eq!(config.max_iterations, 5000);
        assert_eq!(config.time_marching, TimeMarching::RungeKutta4);
        assert_eq!(config.spatial_scheme, SpatialScheme::Roe);
    }

    #[test]
    fn test_density_residuals_max() {
        let res = DensityResiduals {
            continuity: 0.01,
            momentum_x: 0.05,
            momentum_y: 0.003,
            momentum_z: 0.001,
            energy: 0.02,
        };
        assert!((res.max() - 0.05).abs() < 1e-10);
    }

    #[test]
    fn test_density_residuals_l2_norm() {
        let res = DensityResiduals {
            continuity: 3.0,
            momentum_x: 4.0,
            momentum_y: 0.0,
            momentum_z: 0.0,
            energy: 0.0,
        };
        let expected = (9.0_f64 + 16.0_f64).sqrt();
        assert!((res.l2_norm() - expected).abs() < 1e-10);
    }

    #[test]
    fn test_solver_creation() {
        let config = DensityBasedConfig::default();
        let mesh = make_test_mesh();
        let fluid = Fluid::air();

        let solver = DensityBasedSolver::new(config, mesh, fluid);
        assert_eq!(solver.state.density.len(), 2);
    }

    #[test]
    fn test_initialize_from_primitive() {
        let config = DensityBasedConfig::default();
        let mesh = make_test_mesh();
        let fluid = Fluid::air();

        let mut solver = DensityBasedSolver::new(config, mesh, fluid);
        solver.initialize_from_primitive(101325.0, 293.15, [100.0, 0.0, 0.0]);

        // Check density from ideal gas law
        let rho = 101325.0 / (287.058 * 293.15);
        assert!(
            (solver.state.density[0] - rho).abs() < 1e-6,
            "density = {}, expected {}",
            solver.state.density[0],
            rho
        );

        // Check momentum
        assert!(
            (solver.state.momentum_x[0] - rho * 100.0).abs() < 1e-4,
            "momentum_x = {}, expected {}",
            solver.state.momentum_x[0],
            rho * 100.0
        );
    }

    #[test]
    fn test_compute_time_step() {
        let config = DensityBasedConfig::default();
        let mesh = make_test_mesh();
        let fluid = Fluid::air();

        let mut solver = DensityBasedSolver::new(config, mesh, fluid);
        solver.initialize_from_primitive(101325.0, 293.15, [100.0, 0.0, 0.0]);

        let dt = solver.compute_time_step();
        assert!(dt > 0.0, "time step should be positive");
        assert!(dt.is_finite(), "time step should be finite");
    }

    #[test]
    fn test_negative_density_error() {
        let err = DensitySolverError::NegativeDensity {
            cell_index: 5,
            density: -0.1,
        };
        let msg = format!("{err}");
        assert!(msg.contains("negative density"));
        assert!(msg.contains("5"));
    }

    #[test]
    fn test_negative_pressure_error() {
        let err = DensitySolverError::NegativePressure {
            cell_index: 3,
            pressure: -100.0,
        };
        let msg = format!("{err}");
        assert!(msg.contains("negative pressure"));
        assert!(msg.contains("3"));
    }

    #[test]
    fn test_not_converged_error() {
        let err = DensitySolverError::NotConverged {
            iterations: 5000,
            max_residual: 1e-3,
        };
        let msg = format!("{err}");
        assert!(msg.contains("did not converge"));
        assert!(msg.contains("5000"));
    }

    #[test]
    fn test_invalid_config_error() {
        let err = DensitySolverError::InvalidConfig {
            message: "CFL must be positive".to_string(),
        };
        let msg = format!("{err}");
        assert!(msg.contains("invalid configuration"));
        assert!(msg.contains("CFL must be positive"));
    }

    #[test]
    fn test_ausm_flux_uniform_state() {
        let gamma = 1.4;
        let rho = 1.225;
        let u = 100.0;
        let p = 101325.0;
        let ke = 0.5 * u * u;
        let rho_e = p / (gamma - 1.0) + rho * ke;

        let state = [rho, rho * u, 0.0, 0.0, rho_e];
        let normal = [1.0, 0.0, 0.0];

        let flux = ausm_flux(&state, &state, &normal, gamma);
        let euler = euler_flux(&state, &normal, gamma);

        // For uniform state, AUSM should be close to Euler flux
        for k in 0..5 {
            assert!(
                (flux[k] - euler[k]).abs() < 1.0,
                "AUSM flux [{k}] = {}, Euler flux [{k}] = {}",
                flux[k],
                euler[k]
            );
        }
    }

    #[test]
    fn test_van_leer_flux_uniform_state() {
        let gamma = 1.4;
        let rho = 1.225;
        let u = 100.0;
        let p = 101325.0;
        let ke = 0.5 * u * u;
        let rho_e = p / (gamma - 1.0) + rho * ke;

        let state = [rho, rho * u, 0.0, 0.0, rho_e];
        let normal = [1.0, 0.0, 0.0];

        let flux = van_leer_flux(&state, &state, &normal, gamma);
        let euler = euler_flux(&state, &normal, gamma);

        // For uniform state, Van Leer should be close to Euler flux
        for k in 0..5 {
            assert!(
                (flux[k] - euler[k]).abs() / euler[k].abs().max(1.0) < 0.1,
                "Van Leer flux [{k}] = {}, Euler flux [{k}] = {}",
                flux[k],
                euler[k]
            );
        }
    }
}
