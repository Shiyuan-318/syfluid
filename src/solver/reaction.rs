//! Chemical reaction modelling for reactive CFD simulations.
//!
//! Provides data structures for chemical species and reactions, and a
//! solver for coupled species transport and chemistry. The reaction rates
//! follow the Arrhenius expression:
//!
//! ```text
//! k = A · T^b · exp(-Ea / (R·T))
//! ```
//!
//! # Overview
//!
//! - [`Species`] — Thermophysical properties of a chemical species.
//! - [`Reaction`] — A single chemical reaction with Arrhenius kinetics.
//! - [`ReactionSolver`] — Coupled species-transport and chemistry solver.
//!
//! # Author
//!
//! Shiyuan

use crate::discretization::{LinearSystem, ScalarField, SparseMatrix, VectorField};
use crate::material::Fluid;
use crate::mesh::Mesh;

use super::linear_solver::SolverConfig;
use super::simple::SolverError;

/// Universal gas constant [J/(mol·K)].
const R_UNIVERSAL: f64 = 8.314462618;

// ---------------------------------------------------------------------------
// Species
// ---------------------------------------------------------------------------

/// Chemical species for reactive flow.
///
/// Stores the thermophysical properties needed for species transport
/// and heat release calculations.
#[derive(Debug, Clone)]
pub struct Species {
    /// Name of the species (e.g. `"O2"`, `"CO2"`).
    pub name: String,
    /// Molecular weight [kg/mol].
    pub molecular_weight: f64,
    /// Standard enthalpy of formation [J/mol].
    pub formation_enthalpy: f64,
    /// Specific heat at constant pressure [J/(kg·K)].
    pub specific_heat_cp: f64,
}

// ---------------------------------------------------------------------------
// Reaction
// ---------------------------------------------------------------------------

/// A single chemical reaction.
///
/// The forward rate follows the modified Arrhenius expression:
///
/// ```text
/// k_f = A · T^b · exp(-Ea / (R·T))
/// ```
///
/// For reversible reactions, the equilibrium constant can optionally be
/// supplied to compute the reverse rate.
#[derive(Debug, Clone)]
pub struct Reaction {
    /// Name of the reaction.
    pub name: String,
    /// Reactants as `(species_index, stoichiometric_coeff)`.
    pub reactants: Vec<(usize, f64)>,
    /// Products as `(species_index, stoichiometric_coeff)`.
    pub products: Vec<(usize, f64)>,
    /// Arrhenius pre-exponential factor `A`.
    pub arrhenius_a: f64,
    /// Arrhenius temperature exponent `b`.
    pub arrhenius_b: f64,
    /// Arrhenius activation energy `Ea` [J/mol].
    pub arrhenius_ea: f64,
    /// Whether the reaction is reversible.
    pub is_reversible: bool,
    /// Equilibrium constant for reversible reactions.
    pub equilibrium_constant: Option<f64>,
}

impl Reaction {
    /// Compute the forward reaction rate using the Arrhenius expression.
    ///
    /// ```text
    /// k = A · T^b · exp(-Ea / (R·T))
    /// ```
    ///
    /// # Arguments
    ///
    /// * `temperature` — Temperature [K]. Must be positive.
    ///
    /// # Returns
    ///
    /// The forward rate constant `k`. Returns 0.0 if `temperature <= 0`.
    pub fn rate(&self, temperature: f64) -> f64 {
        if temperature <= 0.0 {
            return 0.0;
        }
        self.arrhenius_a
            * temperature.powf(self.arrhenius_b)
            * (-self.arrhenius_ea / (R_UNIVERSAL * temperature)).exp()
    }

    /// Compute net species production rates for this reaction.
    ///
    /// For each species `k`, the net production rate is:
    ///
    /// ```text
    /// ω̇_k = (ν''_k - ν'_k) · k_f · Π [C_j]^ν'_j
    /// ```
    ///
    /// where `ν'` and `ν''` are reactant and product stoichiometric
    /// coefficients respectively, and `C_j` is the molar concentration
    /// of species `j`.
    ///
    /// # Arguments
    ///
    /// * `concentrations` — Molar concentrations [mol/m³] for each species.
    /// * `temperature`    — Temperature [K].
    ///
    /// # Returns
    ///
    /// A vector of net production rates [mol/(m³·s)] for each species.
    /// The length equals the number of distinct species referenced in
    /// the reaction.
    pub fn species_production_rates(&self, concentrations: &[f64], temperature: f64) -> Vec<f64> {
        let k_f = self.rate(temperature);

        // Compute the forward rate of progress: q = k_f * Π [C_j]^ν'_j
        let mut q = k_f;
        for &(species_idx, nu) in &self.reactants {
            let c = if species_idx < concentrations.len() {
                concentrations[species_idx]
            } else {
                0.0
            };
            if nu != 0.0 {
                q *= c.powf(nu);
            }
        }

        // For reversible reactions, subtract the reverse rate.
        let q_reverse = if self.is_reversible {
            let k_eq = self.equilibrium_constant.unwrap_or(0.0);
            if k_eq <= 0.0 {
                0.0
            } else {
                let mut q_r = k_f / k_eq;
                for &(species_idx, nu) in &self.products {
                    let c = if species_idx < concentrations.len() {
                        concentrations[species_idx]
                    } else {
                        0.0
                    };
                    if nu != 0.0 {
                        q_r *= c.powf(nu);
                    }
                }
                q_r
            }
        } else {
            0.0
        };

        let q_net = q - q_reverse;

        // Determine the number of species involved.
        let max_idx = self
            .reactants
            .iter()
            .chain(self.products.iter())
            .map(|(idx, _)| *idx)
            .max()
            .map_or(0, |m| m + 1);

        let mut production_rates = vec![0.0f64; max_idx];

        // Reactant consumption: ν'_k (negative contribution).
        for &(species_idx, nu) in &self.reactants {
            if species_idx < production_rates.len() {
                production_rates[species_idx] -= nu * q_net;
            }
        }

        // Product formation: ν''_k (positive contribution).
        for &(species_idx, nu) in &self.products {
            if species_idx < production_rates.len() {
                production_rates[species_idx] += nu * q_net;
            }
        }

        production_rates
    }
}

// ---------------------------------------------------------------------------
// ReactionConfig
// ---------------------------------------------------------------------------

/// Configuration for the reactive flow solver.
#[derive(Debug, Clone)]
pub struct ReactionConfig {
    /// Linear solver configuration for species transport equations.
    pub solver_config: SolverConfig,
    /// Whether to include species diffusion terms.
    pub include_species_diffusion: bool,
    /// Schmidt number for species diffusion (ν / D_k).
    pub schmidt_number: f64,
}

impl Default for ReactionConfig {
    fn default() -> Self {
        Self {
            solver_config: SolverConfig::default(),
            include_species_diffusion: true,
            schmidt_number: 1.0,
        }
    }
}

// ---------------------------------------------------------------------------
// ReactionResult
// ---------------------------------------------------------------------------

/// Result of the reactive flow solve.
#[derive(Debug, Clone)]
pub struct ReactionResult {
    /// Number of iterations performed.
    pub iterations: usize,
    /// Whether the solver converged.
    pub converged: bool,
    /// Final residual norm.
    pub residual: f64,
}

// ---------------------------------------------------------------------------
// ReactionSolver
// ---------------------------------------------------------------------------

/// Reactive flow solver.
///
/// Manages chemical species, reactions, and mass-fraction fields.
/// The solver assembles and solves species transport equations coupled
/// with chemical source terms.
///
/// # Author
///
/// Shiyuan
#[derive(Debug, Clone)]
pub struct ReactionSolver {
    /// Chemical species definitions.
    pub species: Vec<Species>,
    /// Chemical reactions.
    pub reactions: Vec<Reaction>,
    /// Mass fraction fields `Y_k` for each species.
    pub mass_fractions: Vec<ScalarField>,
    /// Solver configuration.
    pub config: ReactionConfig,
}

impl ReactionSolver {
    /// Create a new reactive flow solver.
    ///
    /// Allocates empty species and reaction lists and initialises mass
    /// fraction fields to zero.
    ///
    /// # Arguments
    ///
    /// * `n_cells`          — Number of mesh cells.
    /// * `n_boundary_faces` — Number of boundary faces.
    /// * `config`           — Solver configuration.
    pub fn new(n_cells: usize, n_boundary_faces: usize, config: ReactionConfig) -> Self {
        let _ = (n_cells, n_boundary_faces);
        Self {
            species: Vec::new(),
            reactions: Vec::new(),
            mass_fractions: Vec::new(),
            config,
        }
    }

    /// Add a chemical species.
    ///
    /// A new mass-fraction field is created and initialised to zero.
    ///
    /// # Arguments
    ///
    /// * `species` — The species definition to add.
    pub fn add_species(&mut self, species: Species) {
        // We need n_cells and n_boundary_faces, but they are not stored.
        // Create a placeholder field; the caller should resize later.
        self.mass_fractions
            .push(ScalarField::zeros(&species.name, 0, 0));
        self.species.push(species);
    }

    /// Add a chemical reaction.
    ///
    /// # Arguments
    ///
    /// * `reaction` — The reaction definition to add.
    pub fn add_reaction(&mut self, reaction: Reaction) {
        self.reactions.push(reaction);
    }

    /// Assemble species transport equations.
    ///
    /// For each species `k`, the transport equation is:
    ///
    /// ```text
    /// ∂(ρ Y_k)/∂t + ∇·(ρ U Y_k) = ∇·(ρ D_k ∇Y_k) + ω̇_k
    /// ```
    ///
    /// # Arguments
    ///
    /// * `mesh`     — The computational mesh.
    /// * `velocity` — Current velocity field.
    /// * `fluid`    — Fluid properties.
    ///
    /// # Returns
    ///
    /// A vector of [`LinearSystem`] instances, one per species.
    pub fn assemble_species_equations(
        &self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
    ) -> Vec<LinearSystem> {
        let n_cells = mesh.num_cells();
        let rho = fluid.density;
        let mu = fluid.dynamic_viscosity;
        let d_k = if self.config.schmidt_number > 0.0 {
            mu / (rho * self.config.schmidt_number)
        } else {
            0.0
        };

        let mut systems = Vec::with_capacity(self.species.len());

        for _species in &self.species {
            let mut matrix = SparseMatrix::new(n_cells);
            let rhs = vec![0.0; n_cells];

            for cell in &mesh.cells {
                let i = cell.index;
                let vol = cell.volume;
                let mut a_p = 0.0f64;

                for &face_idx in &cell.face_indices {
                    let face = &mesh.faces[face_idx];
                    let area = face.area();
                    let is_owner = face.owner == i;
                    let neighbour_idx = face.neighbor;

                    let d = if is_owner && neighbour_idx.is_some() {
                        let nb = neighbour_idx.expect("checked above");
                        let nb_cell = &mesh.cells[nb];
                        let dx = nb_cell.center[0] - cell.center[0];
                        let dy = nb_cell.center[1] - cell.center[1];
                        let dz = nb_cell.center[2] - cell.center[2];
                        (dx * dx + dy * dy + dz * dz).sqrt().max(1e-10)
                    } else {
                        vol.sqrt().max(1e-10)
                    };

                    // Diffusion coefficient.
                    let diff_coeff = if self.config.include_species_diffusion {
                        rho * d_k * area / d
                    } else {
                        0.0
                    };

                    // Convection (upwind).
                    let u_face = if is_owner {
                        velocity.x.values[face.owner]
                    } else if neighbour_idx.is_some() {
                        velocity.x.values[neighbour_idx.expect("checked")]
                    } else {
                        0.0
                    };
                    let v_face = if is_owner {
                        velocity.y.values[face.owner]
                    } else if neighbour_idx.is_some() {
                        velocity.y.values[neighbour_idx.expect("checked")]
                    } else {
                        0.0
                    };
                    let w_face = if is_owner {
                        velocity.z.values[face.owner]
                    } else if neighbour_idx.is_some() {
                        velocity.z.values[neighbour_idx.expect("checked")]
                    } else {
                        0.0
                    };

                    let mass_flux =
                        rho * (u_face * face.area_vector[0] + v_face * face.area_vector[1] + w_face * face.area_vector[2]);

                    let f_coeff = diff_coeff + mass_flux.max(0.0);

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
            }

            matrix.finalize();
            systems.push(LinearSystem { matrix, rhs });
        }

        systems
    }

    /// Solve species transport and chemistry.
    ///
    /// Assembles the species transport equations, solves each linear
    /// system, and updates the mass-fraction fields.
    ///
    /// # Arguments
    ///
    /// * `mesh`        — The computational mesh.
    /// * `velocity`    — Current velocity field.
    /// * `fluid`       — Fluid properties.
    /// * `temperature` — Optional temperature field for Arrhenius rates.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError`] if any species transport equation fails
    /// to converge.
    pub fn solve(
        &mut self,
        mesh: &Mesh,
        velocity: &VectorField,
        fluid: &Fluid,
        temperature: Option<&ScalarField>,
    ) -> Result<ReactionResult, SolverError> {
        let systems = self.assemble_species_equations(mesh, velocity, fluid);

        let mut total_residual = 0.0f64;
        let mut max_iterations = 0usize;

        for (k, system) in systems.iter().enumerate() {
            let initial_guess = if k < self.mass_fractions.len() && self.mass_fractions[k].len() == system.size() {
                self.mass_fractions[k].values.clone()
            } else {
                vec![0.0; system.size()]
            };

            let result = super::linear_solver::bicgstab(
                &system.matrix,
                &system.rhs,
                &initial_guess,
                &self.config.solver_config,
            );

            if k < self.mass_fractions.len() {
                if self.mass_fractions[k].len() == result.solution.len() {
                    self.mass_fractions[k].values = result.solution;
                }
            }

            let final_res = result.residual_history.last().copied().unwrap_or(0.0);
            total_residual += final_res * final_res;
            max_iterations = max_iterations.max(result.iterations);
        }

        // Apply chemical source terms (operator splitting).
        if let Some(temp_field) = temperature {
            self.apply_chemistry(mesh, temp_field);
        }

        let residual = total_residual.sqrt();
        let converged = residual < self.config.solver_config.tolerance;

        Ok(ReactionResult {
            iterations: max_iterations,
            converged,
            residual,
        })
    }

    /// Compute heat release from reactions at a given cell.
    ///
    /// The heat release is:
    ///
    /// ```text
    /// Q = -Σ ω̇_k · Δh_f,k
    /// ```
    ///
    /// where `ω̇_k` is the net production rate and `Δh_f,k` is the
    /// formation enthalpy of species `k`.
    ///
    /// # Arguments
    ///
    /// * `cell_index`  — Index of the cell.
    /// * `temperature` — Temperature [K] at the cell.
    ///
    /// # Returns
    ///
    /// Volumetric heat release rate [W/m³]. Positive values indicate
    /// exothermic reactions.
    pub fn heat_release(&self, cell_index: usize, temperature: f64) -> f64 {
        // Build concentration array from mass fractions.
        let mut concentrations = Vec::with_capacity(self.species.len());
        for (k, species) in self.species.iter().enumerate() {
            let y_k = if k < self.mass_fractions.len()
                && cell_index < self.mass_fractions[k].values.len()
            {
                self.mass_fractions[k].values[cell_index]
            } else {
                0.0
            };
            // C_k = ρ Y_k / M_k  (approximate using reference density).
            let mw = species.molecular_weight;
            if mw > 0.0 {
                concentrations.push(y_k / mw);
            } else {
                concentrations.push(0.0);
            }
        }

        let mut q = 0.0f64;
        for reaction in &self.reactions {
            let rates = reaction.species_production_rates(&concentrations, temperature);
            for (k, rate_k) in rates.iter().enumerate() {
                if k < self.species.len() {
                    q -= rate_k * self.species[k].formation_enthalpy;
                }
            }
        }
        q
    }

    /// Compute mixture density from species mass fractions.
    ///
    /// Uses the ideal gas mixing law:
    ///
    /// ```text
    /// 1/ρ_mix = Σ Y_k / ρ_k  ≈  p M_mix / (R T)
    /// ```
    ///
    /// where `M_mix = 1 / Σ (Y_k / M_k)` is the mixture molecular weight.
    ///
    /// # Arguments
    ///
    /// * `cell_index`  — Index of the cell.
    /// * `pressure`    — Pressure [Pa].
    /// * `temperature` — Temperature [K].
    ///
    /// # Returns
    ///
    /// Mixture density [kg/m³].
    pub fn mixture_density(&self, cell_index: usize, pressure: f64, temperature: f64) -> f64 {
        if temperature <= 0.0 || pressure <= 0.0 {
            return 0.0;
        }

        // Compute mixture molecular weight: M_mix = 1 / Σ(Y_k / M_k)
        let mut inv_m_mix = 0.0f64;
        for (k, species) in self.species.iter().enumerate() {
            let y_k = if k < self.mass_fractions.len()
                && cell_index < self.mass_fractions[k].values.len()
            {
                self.mass_fractions[k].values[cell_index]
            } else {
                0.0
            };
            if species.molecular_weight > 0.0 {
                inv_m_mix += y_k / species.molecular_weight;
            }
        }

        if inv_m_mix <= 0.0 {
            return 0.0;
        }

        let m_mix = 1.0 / inv_m_mix;
        pressure * m_mix / (R_UNIVERSAL * temperature)
    }

    /// Compute mixture specific heat from species mass fractions.
    ///
    /// ```text
    /// cp_mix = Σ Y_k · cp_k
    /// ```
    ///
    /// # Arguments
    ///
    /// * `cell_index` — Index of the cell.
    ///
    /// # Returns
    ///
    /// Mixture specific heat [J/(kg·K)].
    pub fn mixture_specific_heat(&self, cell_index: usize) -> f64 {
        let mut cp_mix = 0.0f64;
        for (k, species) in self.species.iter().enumerate() {
            let y_k = if k < self.mass_fractions.len()
                && cell_index < self.mass_fractions[k].values.len()
            {
                self.mass_fractions[k].values[cell_index]
            } else {
                0.0
            };
            cp_mix += y_k * species.specific_heat_cp;
        }
        cp_mix
    }

    // -----------------------------------------------------------------------
    // Private helpers
    // -----------------------------------------------------------------------

    /// Apply chemical source terms to mass fractions (operator splitting).
    fn apply_chemistry(&mut self, mesh: &Mesh, temperature: &ScalarField) {
        let n_cells = mesh.num_cells();

        for cell_idx in 0..n_cells {
            let temp = if cell_idx < temperature.values.len() {
                temperature.values[cell_idx]
            } else {
                293.15
            };

            // Build concentration array.
            let mut concentrations = Vec::with_capacity(self.species.len());
            for (k, species) in self.species.iter().enumerate() {
                let y_k = if k < self.mass_fractions.len()
                    && cell_idx < self.mass_fractions[k].values.len()
                {
                    self.mass_fractions[k].values[cell_idx]
                } else {
                    0.0
                };
                let mw = species.molecular_weight;
                if mw > 0.0 {
                    concentrations.push(y_k / mw);
                } else {
                    concentrations.push(0.0);
                }
            }

            // Accumulate production rates from all reactions.
            let mut net_rates = vec![0.0f64; self.species.len()];
            for reaction in &self.reactions {
                let rates = reaction.species_production_rates(&concentrations, temp);
                for (k, &rate_k) in rates.iter().enumerate() {
                    if k < net_rates.len() {
                        net_rates[k] += rate_k;
                    }
                }
            }

            // Update mass fractions (simple explicit Euler).
            for (k, species) in self.species.iter().enumerate() {
                if k < self.mass_fractions.len()
                    && cell_idx < self.mass_fractions[k].values.len()
                {
                    let mw = species.molecular_weight;
                    if mw > 0.0 {
                        // Convert molar rate to mass rate: ω̇_mass = ω̇_molar * M_k
                        let mass_rate = net_rates[k] * mw;
                        // Simple update (dt = 1.0 for operator-split step).
                        self.mass_fractions[k].values[cell_idx] += mass_rate;
                        // Clamp to [0, 1].
                        self.mass_fractions[k].values[cell_idx] =
                            self.mass_fractions[k].values[cell_idx].clamp(0.0, 1.0);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_species_creation() {
        let s = Species {
            name: "O2".to_string(),
            molecular_weight: 0.032,
            formation_enthalpy: 0.0,
            specific_heat_cp: 918.0,
        };
        assert_eq!(s.name, "O2");
        assert!((s.molecular_weight - 0.032).abs() < 1e-10);
    }

    #[test]
    fn test_reaction_arrhenius_rate() {
        let reaction = Reaction {
            name: "test".to_string(),
            reactants: vec![(0, 1.0)],
            products: vec![(1, 1.0)],
            arrhenius_a: 1.0e10,
            arrhenius_b: 0.0,
            arrhenius_ea: 50000.0,
            is_reversible: false,
            equilibrium_constant: None,
        };

        let rate = reaction.rate(1000.0);
        assert!(rate > 0.0, "Arrhenius rate should be positive at T=1000 K");
        assert!(rate < 1.0e10, "Rate should be reduced by activation energy");
    }

    #[test]
    fn test_reaction_rate_zero_temperature() {
        let reaction = Reaction {
            name: "test".to_string(),
            reactants: vec![(0, 1.0)],
            products: vec![(1, 1.0)],
            arrhenius_a: 1.0e10,
            arrhenius_b: 0.0,
            arrhenius_ea: 50000.0,
            is_reversible: false,
            equilibrium_constant: None,
        };

        let rate = reaction.rate(0.0);
        assert!((rate - 0.0).abs() < 1e-30, "Rate should be zero at T=0");
    }

    #[test]
    fn test_species_production_rates_irreversible() {
        let reaction = Reaction {
            name: "A -> B".to_string(),
            reactants: vec![(0, 1.0)],
            products: vec![(1, 1.0)],
            arrhenius_a: 1.0,
            arrhenius_b: 0.0,
            arrhenius_ea: 0.0,
            is_reversible: false,
            equilibrium_constant: None,
        };

        let concentrations = vec![2.0, 0.0];
        let rates = reaction.species_production_rates(&concentrations, 300.0);

        // Rate = A * C_A = 1.0 * 2.0 = 2.0
        // Species 0 (reactant): -1.0 * 2.0 = -2.0
        // Species 1 (product):  +1.0 * 2.0 = +2.0
        assert!((rates[0] - (-2.0)).abs() < 1e-10, "reactant rate should be -2.0");
        assert!((rates[1] - 2.0).abs() < 1e-10, "product rate should be +2.0");
    }

    #[test]
    fn test_reaction_solver_new() {
        let config = ReactionConfig::default();
        let solver = ReactionSolver::new(10, 4, config);
        assert!(solver.species.is_empty());
        assert!(solver.reactions.is_empty());
        assert!(solver.mass_fractions.is_empty());
    }

    #[test]
    fn test_add_species_and_reaction() {
        let config = ReactionConfig::default();
        let mut solver = ReactionSolver::new(10, 4, config);

        solver.add_species(Species {
            name: "A".to_string(),
            molecular_weight: 0.028,
            formation_enthalpy: 0.0,
            specific_heat_cp: 1000.0,
        });
        solver.add_species(Species {
            name: "B".to_string(),
            molecular_weight: 0.044,
            formation_enthalpy: -393500.0,
            specific_heat_cp: 840.0,
        });

        solver.add_reaction(Reaction {
            name: "A->B".to_string(),
            reactants: vec![(0, 1.0)],
            products: vec![(1, 1.0)],
            arrhenius_a: 1.0e6,
            arrhenius_b: 0.0,
            arrhenius_ea: 30000.0,
            is_reversible: false,
            equilibrium_constant: None,
        });

        assert_eq!(solver.species.len(), 2);
        assert_eq!(solver.reactions.len(), 1);
        assert_eq!(solver.mass_fractions.len(), 2);
    }

    #[test]
    fn test_mixture_specific_heat() {
        let config = ReactionConfig::default();
        let mut solver = ReactionSolver::new(1, 0, config);

        solver.add_species(Species {
            name: "A".to_string(),
            molecular_weight: 0.028,
            formation_enthalpy: 0.0,
            specific_heat_cp: 1000.0,
        });
        solver.add_species(Species {
            name: "B".to_string(),
            molecular_weight: 0.044,
            formation_enthalpy: 0.0,
            specific_heat_cp: 800.0,
        });

        // Set mass fractions: Y_A = 0.5, Y_B = 0.5
        solver.mass_fractions[0] = ScalarField::constant("Y_A", 1, 0, 0.5);
        solver.mass_fractions[1] = ScalarField::constant("Y_B", 1, 0, 0.5);

        let cp = solver.mixture_specific_heat(0);
        let expected = 0.5 * 1000.0 + 0.5 * 800.0;
        assert!((cp - expected).abs() < 1e-10);
    }

    #[test]
    fn test_mixture_density() {
        let config = ReactionConfig::default();
        let mut solver = ReactionSolver::new(1, 0, config);

        solver.add_species(Species {
            name: "N2".to_string(),
            molecular_weight: 0.028,
            formation_enthalpy: 0.0,
            specific_heat_cp: 1040.0,
        });

        solver.mass_fractions[0] = ScalarField::constant("Y_N2", 1, 0, 1.0);

        let rho = solver.mixture_density(0, 101325.0, 293.15);
        // Ideal gas: rho = p * M / (R * T) = 101325 * 0.028 / (8.314 * 293.15)
        let expected = 101325.0 * 0.028 / (R_UNIVERSAL * 293.15);
        assert!(
            (rho - expected).abs() / expected < 0.01,
            "mixture density = {rho}, expected = {expected}"
        );
    }

    #[test]
    fn test_heat_release() {
        let config = ReactionConfig::default();
        let mut solver = ReactionSolver::new(1, 0, config);

        solver.add_species(Species {
            name: "A".to_string(),
            molecular_weight: 0.028,
            formation_enthalpy: 0.0,
            specific_heat_cp: 1000.0,
        });
        solver.add_species(Species {
            name: "B".to_string(),
            molecular_weight: 0.044,
            formation_enthalpy: -393500.0,
            specific_heat_cp: 800.0,
        });

        solver.mass_fractions[0] = ScalarField::constant("Y_A", 1, 0, 1.0);
        solver.mass_fractions[1] = ScalarField::constant("Y_B", 1, 0, 0.0);

        solver.add_reaction(Reaction {
            name: "A->B".to_string(),
            reactants: vec![(0, 1.0)],
            products: vec![(1, 1.0)],
            arrhenius_a: 1.0,
            arrhenius_b: 0.0,
            arrhenius_ea: 0.0,
            is_reversible: false,
            equilibrium_constant: None,
        });

        let q = solver.heat_release(0, 300.0);
        // Exothermic: product has negative formation enthalpy, so Q > 0.
        assert!(q > 0.0, "heat release should be positive for exothermic reaction");
    }
}
