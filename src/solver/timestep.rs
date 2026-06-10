//! Adaptive time stepping based on CFL condition.
//!
//! Provides adaptive time step control for transient CFD simulations.
//! The time step is adjusted dynamically based on the Courant-Friedrichs-Lewy
//! (CFL) condition to ensure numerical stability while maximizing simulation
//! efficiency.
//!
//! # CFL Condition
//!
//! The Courant number for a cell is defined as:
//!
//! ```text
//! Co = (|U| + c_s) * Δt / Δx
//! ```
//!
//! where `|U|` is the velocity magnitude, `c_s` is the speed of sound
//! (or zero for incompressible flow), `Δt` is the time step, and `Δx`
//! is a characteristic cell length.
//!
//! # Adaptive Strategy
//!
//! - If `max(Co) > CFL_max`: decrease `Δt` by at most `shrink_factor`
//! - If `max(Co) < CFL_target`: increase `Δt` by at most `growth_factor`
//! - `Δt` is clamped to `[Δt_min, Δt_max]`
//!
//! # Author
//!
//! Shiyuan

use crate::discretization::VectorField;
use crate::material::Fluid;
use crate::mesh::{Cell, Mesh};

// ---------------------------------------------------------------------------
// AdaptiveTimeStepper
// ---------------------------------------------------------------------------

/// Adaptive time stepping controller based on the CFL condition.
///
/// Adjusts the simulation time step dynamically to maintain the Courant
/// number within a target range, ensuring numerical stability while
/// maximizing time step size for efficiency.
///
/// # Example
///
/// ```ignore
/// use syfluid::solver::timestep::AdaptiveTimeStepper;
/// use syfluid::material::Fluid;
/// use syfluid::mesh::Mesh;
/// use syfluid::discretization::VectorField;
///
/// let mut stepper = AdaptiveTimeStepper::new(0.5, 1e-6, 1.0, 10.0);
/// while !stepper.is_finished() {
///     let dt = stepper.advance(&mesh, &velocity, &fluid);
///     // ... solve equations with dt ...
/// }
/// ```
///
/// # Author
///
/// Shiyuan
pub struct AdaptiveTimeStepper {
    /// Target CFL number (desired maximum Courant number).
    pub cfl_target: f64,
    /// Maximum allowed CFL number (hard limit for stability).
    pub cfl_max: f64,
    /// Minimum allowed time step [s].
    pub dt_min: f64,
    /// Maximum allowed time step [s].
    pub dt_max: f64,
    /// Current time step [s].
    pub dt: f64,
    /// Maximum growth factor per step (e.g., 1.2 for 20% increase).
    pub growth_factor: f64,
    /// Maximum shrink factor per step (e.g., 0.5 for 50% decrease).
    pub shrink_factor: f64,
    /// Current simulation time [s].
    pub time: f64,
    /// End time of the simulation [s].
    pub end_time: f64,
}

impl AdaptiveTimeStepper {
    /// Create a new adaptive time stepper.
    ///
    /// # Arguments
    ///
    /// * `cfl_target` — Target CFL number (e.g., 0.5).
    /// * `dt_min` — Minimum time step [s].
    /// * `dt_max` — Maximum time step [s].
    /// * `end_time` — Simulation end time [s].
    ///
    /// The initial time step is set to `dt_max`, and the simulation
    /// starts at `time = 0`.
    pub fn new(cfl_target: f64, dt_min: f64, dt_max: f64, end_time: f64) -> Self {
        Self {
            cfl_target,
            cfl_max: cfl_target * 2.0,
            dt_min,
            dt_max,
            dt: dt_max,
            growth_factor: 1.2,
            shrink_factor: 0.5,
            time: 0.0,
            end_time,
        }
    }

    /// Compute the maximum allowable time step based on the CFL condition.
    ///
    /// Scans all cells in the mesh and computes the minimum time step
    /// that satisfies the CFL constraint:
    ///
    /// ```text
    /// Δt_CFL = min_i (Δx_i / (|U_i| + ν_i/Δx_i))
    /// ```
    ///
    /// where `Δx_i` is the characteristic cell length, `|U_i|` is the
    /// velocity magnitude, and `ν_i` is the kinematic viscosity (for
    /// the diffusive CFL limit).
    ///
    /// # Arguments
    ///
    /// * `mesh` — The computational mesh.
    /// * `velocity` — Current velocity field.
    /// * `fluid` — Fluid properties.
    ///
    /// # Returns
    ///
    /// The maximum allowable time step [s] based on the CFL condition.
    /// Returns `dt_max` if the mesh is empty or all velocities are zero.
    pub fn compute_dt_from_cfl(
        &self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
    ) -> f64 {
        if mesh.cells.is_empty() {
            return self.dt_max;
        }

        let nu = fluid.kinematic_viscosity();
        let mut dt_cfl = f64::INFINITY;

        for cell in &mesh.cells {
            let cell_index = cell.index;
            let u = [
                velocity.x.values[cell_index],
                velocity.y.values[cell_index],
                velocity.z.values[cell_index],
            ];
            let u_mag = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();

            // Characteristic cell length: Δx = V^(1/3) for 3D, V^(1/2) for 2D
            let dx = if mesh.dimension == 3 {
                cell.volume.cbrt()
            } else {
                cell.volume.sqrt()
            };

            if dx < f64::EPSILON {
                continue;
            }

            // Convective CFL: Δt_conv = Δx / |U|
            let dt_conv = if u_mag > f64::EPSILON {
                dx / u_mag
            } else {
                f64::INFINITY
            };

            // Diffusive CFL: Δt_diff = Δx² / (2ν)
            let dt_diff = if nu > f64::EPSILON {
                dx * dx / (2.0 * nu)
            } else {
                f64::INFINITY
            };

            // Take the minimum of convective and diffusive limits
            let dt_cell = dt_conv.min(dt_diff);

            if dt_cell < dt_cfl {
                dt_cfl = dt_cell;
            }
        }

        if dt_cfl.is_infinite() {
            self.dt_max
        } else {
            // Scale by target CFL and clamp to [dt_min, dt_max]
            (dt_cfl * self.cfl_target).clamp(self.dt_min, self.dt_max)
        }
    }

    /// Compute the CFL number for each cell.
    ///
    /// Returns a vector of Courant numbers, one per cell.
    ///
    /// # Arguments
    ///
    /// * `mesh` — The computational mesh.
    /// * `velocity` — Current velocity field.
    /// * `fluid` — Fluid properties.
    /// * `dt` — The time step to evaluate.
    ///
    /// # Returns
    ///
    /// A vector of CFL numbers with length equal to the number of cells.
    pub fn compute_cfl_field(
        &self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
        dt: f64,
    ) -> Vec<f64> {
        let nu = fluid.kinematic_viscosity();
        mesh.cells
            .iter()
            .map(|cell| self.cell_courant(cell, &[
                velocity.x.values[cell.index],
                velocity.y.values[cell.index],
                velocity.z.values[cell.index],
            ], nu, dt))
            .collect()
    }

    /// Compute the maximum CFL number in the domain.
    ///
    /// # Arguments
    ///
    /// * `mesh` — The computational mesh.
    /// * `velocity` — Current velocity field.
    /// * `fluid` — Fluid properties.
    /// * `dt` — The time step to evaluate.
    ///
    /// # Returns
    ///
    /// The maximum Courant number across all cells.
    pub fn max_cfl(
        &self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
        dt: f64,
    ) -> f64 {
        let cfl_field = self.compute_cfl_field(mesh, velocity, fluid, dt);
        cfl_field.into_iter().fold(0.0_f64, f64::max)
    }

    /// Advance the time step with adaptive control.
    ///
    /// Computes the optimal time step based on the current velocity field,
    /// applies growth/shrink limits, and advances the simulation time.
    ///
    /// # Arguments
    ///
    /// * `mesh` — The computational mesh.
    /// * `velocity` — Current velocity field.
    /// * `fluid` — Fluid properties.
    ///
    /// # Returns
    ///
    /// The new time step `dt` that will be used for the next iteration.
    pub fn advance(&mut self, mesh: &Mesh, velocity: &VectorField, fluid: &Fluid) -> f64 {
        // Compute the CFL-based time step
        let dt_cfl = self.compute_dt_from_cfl(mesh, velocity, fluid);

        // Compute current max CFL with existing dt
        let current_max_cfl = self.max_cfl(mesh, velocity, fluid, self.dt);

        // Determine the desired new dt
        let dt_desired = if current_max_cfl > self.cfl_max {
            // CFL too high — shrink dt
            self.dt * self.shrink_factor
        } else if current_max_cfl < self.cfl_target {
            // CFL below target — grow dt
            self.dt * self.growth_factor
        } else {
            // CFL in acceptable range — use CFL-based dt
            dt_cfl
        };

        // Apply growth/shrink limits relative to current dt
        let dt_max_growth = self.dt * self.growth_factor;
        let dt_max_shrink = self.dt * self.shrink_factor;

        let mut new_dt = dt_desired;
        if new_dt > dt_max_growth {
            new_dt = dt_max_growth;
        }
        if new_dt < dt_max_shrink {
            new_dt = dt_max_shrink;
        }

        // Clamp to [dt_min, dt_max]
        new_dt = new_dt.clamp(self.dt_min, self.dt_max);

        // Don't overshoot end_time
        if self.time + new_dt > self.end_time {
            new_dt = self.end_time - self.time;
            if new_dt < self.dt_min {
                new_dt = self.dt_min;
            }
        }

        self.dt = new_dt;
        self.time += self.dt;

        self.dt
    }

    /// Check if the simulation has reached the end time.
    ///
    /// # Returns
    ///
    /// `true` if the current simulation time has reached or exceeded
    /// the end time.
    pub fn is_finished(&self) -> bool {
        self.time >= self.end_time - f64::EPSILON
    }

    /// Compute the Courant number for a single cell.
    ///
    /// The Courant number combines convective and diffusive contributions:
    ///
    /// ```text
    /// Co = |U| * Δt / Δx + ν * Δt / Δx²
    /// ```
    ///
    /// # Arguments
    ///
    /// * `cell` — The mesh cell.
    /// * `velocity` — Velocity vector at the cell center.
    /// * `nu` — Kinematic viscosity.
    /// * `dt` — Time step.
    ///
    /// # Returns
    ///
    /// The Courant number for the cell.
    fn cell_courant(
        &self,
        cell: &Cell,
        velocity: &[f64; 3],
        nu: f64,
        dt: f64,
    ) -> f64 {
        let u_mag = (velocity[0] * velocity[0]
            + velocity[1] * velocity[1]
            + velocity[2] * velocity[2])
        .sqrt();

        // Characteristic cell length
        let dx = if cell.volume > f64::EPSILON {
            cell.volume.cbrt()
        } else {
            f64::EPSILON
        };

        // Convective Courant number
        let co_conv = if dx > f64::EPSILON {
            u_mag * dt / dx
        } else {
            0.0
        };

        // Diffusive Courant number
        let co_diff = if dx > f64::EPSILON && nu > f64::EPSILON {
            nu * dt / (dx * dx)
        } else {
            0.0
        };

        co_conv + co_diff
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
    fn test_adaptive_time_stepper_new() {
        let stepper = AdaptiveTimeStepper::new(0.5, 1e-6, 1.0, 10.0);
        assert!((stepper.cfl_target - 0.5).abs() < 1e-10);
        assert!((stepper.dt_min - 1e-6).abs() < 1e-15);
        assert!((stepper.dt_max - 1.0).abs() < 1e-10);
        assert!((stepper.dt - 1.0).abs() < 1e-10);
        assert!((stepper.time - 0.0).abs() < 1e-10);
        assert!((stepper.end_time - 10.0).abs() < 1e-10);
        assert!((stepper.growth_factor - 1.2).abs() < 1e-10);
        assert!((stepper.shrink_factor - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_compute_dt_from_cfl_zero_velocity() {
        let mesh = build_test_mesh();
        let stepper = AdaptiveTimeStepper::new(0.5, 1e-6, 1.0, 10.0);
        let velocity = VectorField::zeros("U", mesh.num_cells(), mesh.num_boundary_faces());
        let fluid = Fluid::air();

        let dt = stepper.compute_dt_from_cfl(&mesh, &velocity, &fluid);
        // With zero velocity, convective CFL is infinite; diffusive CFL limits
        assert!(dt > 0.0);
        assert!(dt <= stepper.dt_max);
    }

    #[test]
    fn test_compute_dt_from_cfl_with_velocity() {
        let mesh = build_test_mesh();
        let stepper = AdaptiveTimeStepper::new(0.5, 1e-6, 1.0, 10.0);
        let velocity = VectorField::constant("U", mesh.num_cells(), mesh.num_boundary_faces(), 10.0, 0.0, 0.0);
        let fluid = Fluid::air();

        let dt = stepper.compute_dt_from_cfl(&mesh, &velocity, &fluid);
        assert!(dt > 0.0);
        assert!(dt <= stepper.dt_max);
        // With velocity, dt should be smaller than dt_max
        assert!(dt < stepper.dt_max);
    }

    #[test]
    fn test_compute_cfl_field() {
        let mesh = build_test_mesh();
        let stepper = AdaptiveTimeStepper::new(0.5, 1e-6, 1.0, 10.0);
        let velocity = VectorField::constant("U", mesh.num_cells(), mesh.num_boundary_faces(), 1.0, 0.0, 0.0);
        let fluid = Fluid::air();
        let dt = 0.01;

        let cfl_field = stepper.compute_cfl_field(&mesh, &velocity, &fluid, dt);
        assert_eq!(cfl_field.len(), mesh.num_cells());
        for co in &cfl_field {
            assert!(*co >= 0.0);
        }
    }

    #[test]
    fn test_max_cfl() {
        let mesh = build_test_mesh();
        let stepper = AdaptiveTimeStepper::new(0.5, 1e-6, 1.0, 10.0);
        let velocity = VectorField::constant("U", mesh.num_cells(), mesh.num_boundary_faces(), 1.0, 0.0, 0.0);
        let fluid = Fluid::air();
        let dt = 0.01;

        let max_co = stepper.max_cfl(&mesh, &velocity, &fluid, dt);
        assert!(max_co >= 0.0);

        // Should equal the max of the CFL field
        let cfl_field = stepper.compute_cfl_field(&mesh, &velocity, &fluid, dt);
        let expected_max = cfl_field.iter().fold(0.0_f64, |a, &b| a.max(b));
        assert!((max_co - expected_max).abs() < 1e-14);
    }

    #[test]
    fn test_is_finished() {
        let mut stepper = AdaptiveTimeStepper::new(0.5, 1e-6, 1.0, 10.0);
        assert!(!stepper.is_finished());

        stepper.time = 10.0;
        assert!(stepper.is_finished());

        stepper.time = 5.0;
        assert!(!stepper.is_finished());
    }

    #[test]
    fn test_advance_increases_time() {
        let mesh = build_test_mesh();
        let mut stepper = AdaptiveTimeStepper::new(0.5, 1e-6, 1.0, 10.0);
        let velocity = VectorField::zeros("U", mesh.num_cells(), mesh.num_boundary_faces());
        let fluid = Fluid::air();

        let initial_time = stepper.time;
        let dt = stepper.advance(&mesh, &velocity, &fluid);
        assert!(stepper.time > initial_time);
        assert!(dt > 0.0);
    }

    #[test]
    fn test_advance_respects_end_time() {
        let mesh = build_test_mesh();
        let mut stepper = AdaptiveTimeStepper::new(0.5, 1e-6, 1.0, 10.0);
        stepper.time = 9.5;
        let velocity = VectorField::zeros("U", mesh.num_cells(), mesh.num_boundary_faces());
        let fluid = Fluid::air();

        let _dt = stepper.advance(&mesh, &velocity, &fluid);
        // Should not overshoot end_time
        assert!(stepper.time <= stepper.end_time + f64::EPSILON);
    }

    #[test]
    fn test_cell_courant_zero_velocity() {
        let stepper = AdaptiveTimeStepper::new(0.5, 1e-6, 1.0, 10.0);
        let cell = Cell::new(0, [0.5, 0.5, 0.0], 1.0, vec![], vec![], vec![]);
        let velocity = [0.0, 0.0, 0.0];
        let nu = 1.5e-5;
        let dt = 0.01;

        let co = stepper.cell_courant(&cell, &velocity, nu, dt);
        // With zero velocity, only diffusive CFL contributes
        assert!(co >= 0.0);
    }

    #[test]
    fn test_cell_courant_with_velocity() {
        let stepper = AdaptiveTimeStepper::new(0.5, 1e-6, 1.0, 10.0);
        let cell = Cell::new(0, [0.5, 0.5, 0.0], 1.0, vec![], vec![], vec![]);
        let velocity = [10.0, 0.0, 0.0];
        let nu = 1.5e-5;
        let dt = 0.001;

        let co = stepper.cell_courant(&cell, &velocity, nu, dt);
        assert!(co > 0.0);
        // Convective CFL: 10.0 * 0.001 / 1.0 = 0.01
        assert!(co > 0.005);
    }

    #[test]
    fn test_dt_clamped_to_min() {
        let mesh = build_test_mesh();
        let mut stepper = AdaptiveTimeStepper::new(0.5, 1e-6, 1.0, 10.0);
        // Very high velocity should push dt toward dt_min
        let velocity = VectorField::constant("U", mesh.num_cells(), mesh.num_boundary_faces(), 1e6, 0.0, 0.0);
        let fluid = Fluid::air();

        let dt = stepper.compute_dt_from_cfl(&mesh, &velocity, &fluid);
        assert!(dt >= stepper.dt_min);
    }
}
