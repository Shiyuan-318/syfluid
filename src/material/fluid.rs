//! Fluid type definitions and properties for SyFluid CFD solver.
//!
//! Provides the [`Fluid`] struct and [`FluidType`] enum for representing
//! working fluids with their thermophysical properties. Includes constructors
//! for common fluids (air, water) and methods for computing temperature- and
//! pressure-dependent properties.
//!
//! Author: Shiyuan

use crate::material::property::{boussinesq_buoyancy, polynomial_evaluate, IdealGas, PropertyError};

/// Classification of fluid types.
///
/// Distinguishes between common predefined fluids and user-defined custom fluids.
/// The variant is used to select appropriate property models (e.g., Sutherland's
/// law for gases, constant properties for liquids).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FluidType {
    /// Air (ideal gas with Sutherland viscosity).
    Air,
    /// Water (incompressible liquid).
    Water,
    /// Oil (incompressible liquid, typically higher viscosity).
    Oil,
    /// User-defined custom fluid.
    Custom,
}

/// Thermophysical properties of a working fluid.
///
/// Stores reference-state properties and provides methods for computing
/// temperature- and pressure-dependent properties. For compressible fluids
/// (e.g., air), density is computed from the equation of state; for
/// incompressible fluids, the reference density is used.
///
/// # Examples
///
/// ```
/// use syfluid::material::fluid::Fluid;
///
/// let air = Fluid::air();
/// assert!(air.is_compressible);
///
/// let rho = air.density_at(293.15, 101325.0).expect("valid inputs");
/// assert!(rho > 0.0);
/// ```
#[derive(Debug, Clone)]
pub struct Fluid {
    /// Name identifier for the fluid.
    pub name: String,

    /// Classification of the fluid type.
    pub fluid_type: FluidType,

    /// Reference density [kg/m³].
    pub density: f64,

    /// Reference dynamic viscosity [Pa·s].
    pub dynamic_viscosity: f64,

    /// Specific heat capacity at constant pressure [J/(kg·K)].
    pub specific_heat: f64,

    /// Thermal conductivity [W/(m·K)].
    pub thermal_conductivity: f64,

    /// Reference temperature [K].
    pub reference_temperature: f64,

    /// Reference pressure [Pa].
    pub reference_pressure: f64,

    /// Whether the fluid is treated as compressible.
    pub is_compressible: bool,

    /// Thermal expansion coefficient [1/K].
    ///
    /// Used in the Boussinesq approximation for buoyancy-driven flows.
    /// For an ideal gas, beta ≈ 1/T_ref.
    pub thermal_expansion: f64,

    /// Optional ideal gas model for compressible fluids.
    ///
    /// When set, density is computed from the equation of state and
    /// viscosity from Sutherland's law.
    ideal_gas: Option<IdealGas>,

    /// Optional polynomial coefficients for temperature-dependent thermal conductivity.
    ///
    /// `k_coefficients[i]` is the coefficient of T^i in the polynomial expansion.
    k_coefficients: Option<Vec<f64>>,

    /// Optional polynomial coefficients for temperature-dependent specific heat.
    ///
    /// `cp_coefficients[i]` is the coefficient of T^i in the polynomial expansion.
    cp_coefficients: Option<Vec<f64>>,
}

impl Fluid {
    /// Creates a fluid with standard air properties at 20°C (293.15 K).
    ///
    /// Properties:
    /// - Density: 1.204 kg/m³ (at 20°C, 1 atm)
    /// - Dynamic viscosity: 1.813e-5 Pa·s (Sutherland's law at 20°C)
    /// - Specific heat (cp): 1005.0 J/(kg·K)
    /// - Thermal conductivity: 0.0262 W/(m·K)
    /// - Thermal expansion: 3.41e-3 1/K (≈ 1/T_ref for ideal gas)
    /// - Compressible: yes
    ///
    /// The ideal gas model with Sutherland's law is attached for
    /// temperature-dependent density and viscosity calculations.
    pub fn air() -> Self {
        Self {
            name: "Air".to_string(),
            fluid_type: FluidType::Air,
            density: 1.204,
            dynamic_viscosity: 1.813e-5,
            specific_heat: 1005.0,
            thermal_conductivity: 0.0262,
            reference_temperature: 293.15,
            reference_pressure: 101325.0,
            is_compressible: true,
            thermal_expansion: 1.0 / 293.15,
            ideal_gas: Some(IdealGas::air()),
            k_coefficients: None,
            cp_coefficients: None,
        }
    }

    /// Creates a fluid with standard water properties at 20°C (293.15 K).
    ///
    /// Properties:
    /// - Density: 998.2 kg/m³
    /// - Dynamic viscosity: 1.002e-3 Pa·s
    /// - Specific heat (cp): 4182.0 J/(kg·K)
    /// - Thermal conductivity: 0.6 W/(m·K)
    /// - Thermal expansion: 2.07e-4 1/K
    /// - Compressible: no
    pub fn water() -> Self {
        Self {
            name: "Water".to_string(),
            fluid_type: FluidType::Water,
            density: 998.2,
            dynamic_viscosity: 1.002e-3,
            specific_heat: 4182.0,
            thermal_conductivity: 0.6,
            reference_temperature: 293.15,
            reference_pressure: 101325.0,
            is_compressible: false,
            thermal_expansion: 2.07e-4,
            ideal_gas: None,
            k_coefficients: None,
            cp_coefficients: None,
        }
    }

    /// Computes the density at the given temperature and pressure.
    ///
    /// For compressible fluids with an ideal gas model, density is computed
    /// from the equation of state: rho = p / (R * T).
    ///
    /// For incompressible fluids, the reference density is returned unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`PropertyError`] if the ideal gas model encounters invalid
    /// inputs (e.g., non-positive temperature or pressure).
    pub fn density_at(&self, temperature: f64, pressure: f64) -> Result<f64, PropertyError> {
        if let Some(ref ig) = self.ideal_gas {
            ig.density(temperature, pressure)
        } else {
            Ok(self.density)
        }
    }

    /// Computes the dynamic viscosity at the given temperature.
    ///
    /// For fluids with an ideal gas model, Sutherland's law is used:
    /// mu = mu_ref * (T / T_ref)^(3/2) * (T_ref + S) / (T + S)
    ///
    /// For incompressible fluids without temperature-dependent viscosity,
    /// the reference dynamic viscosity is returned.
    ///
    /// # Errors
    ///
    /// Returns [`PropertyError`] if Sutherland's law encounters invalid
    /// inputs (e.g., non-positive temperature).
    pub fn viscosity_at(&self, temperature: f64) -> Result<f64, PropertyError> {
        if let Some(ref ig) = self.ideal_gas {
            ig.viscosity_sutherland(temperature)
        } else {
            Ok(self.dynamic_viscosity)
        }
    }

    /// Computes the kinematic viscosity at reference conditions.
    ///
    /// nu = mu / rho
    ///
    /// Uses the reference density and dynamic viscosity stored in the struct.
    pub fn kinematic_viscosity(&self) -> f64 {
        self.dynamic_viscosity / self.density
    }

    /// Computes the thermal conductivity at the given temperature.
    ///
    /// If polynomial coefficients for thermal conductivity are set, evaluates
    /// the polynomial. Otherwise returns the reference thermal conductivity.
    ///
    /// # Errors
    ///
    /// Returns [`PropertyError`] if polynomial evaluation fails.
    pub fn thermal_conductivity_at(&self, temperature: f64) -> Result<f64, PropertyError> {
        if let Some(ref coeffs) = self.k_coefficients {
            polynomial_evaluate(coeffs, temperature)
        } else {
            Ok(self.thermal_conductivity)
        }
    }

    /// Computes the specific heat at the given temperature.
    ///
    /// If polynomial coefficients for specific heat are set, evaluates
    /// the polynomial. Otherwise returns the reference specific heat.
    ///
    /// # Errors
    ///
    /// Returns [`PropertyError`] if polynomial evaluation fails.
    pub fn specific_heat_at(&self, temperature: f64) -> Result<f64, PropertyError> {
        if let Some(ref coeffs) = self.cp_coefficients {
            polynomial_evaluate(coeffs, temperature)
        } else {
            Ok(self.specific_heat)
        }
    }

    /// Computes the Boussinesq buoyancy source term.
    ///
    /// Returns `rho_ref * beta * (T - T_ref) * g`, suitable for
    /// buoyancy-driven incompressible flow simulations.
    ///
    /// # Arguments
    ///
    /// * `temperature` - Local temperature [K]
    /// * `gravity` - Gravitational acceleration magnitude [m/s²]
    pub fn boussinesq_source(&self, temperature: f64, gravity: f64) -> f64 {
        boussinesq_buoyancy(
            self.density,
            self.thermal_expansion,
            temperature,
            self.reference_temperature,
            gravity,
        )
    }

    /// Sets polynomial coefficients for temperature-dependent thermal conductivity.
    ///
    /// The coefficients are in ascending order of powers:
    /// `coefficients[i]` is the coefficient of T^i.
    pub fn set_k_polynomial(&mut self, coefficients: Vec<f64>) {
        self.k_coefficients = Some(coefficients);
    }

    /// Sets polynomial coefficients for temperature-dependent specific heat.
    ///
    /// The coefficients are in ascending order of powers:
    /// `coefficients[i]` is the coefficient of T^i.
    pub fn set_cp_polynomial(&mut self, coefficients: Vec<f64>) {
        self.cp_coefficients = Some(coefficients);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_air_constructor() {
        let air = Fluid::air();
        assert_eq!(air.name, "Air");
        assert_eq!(air.fluid_type, FluidType::Air);
        assert!(air.is_compressible);
        assert!((air.density - 1.204).abs() < 0.01);
        assert!((air.dynamic_viscosity - 1.813e-5).abs() < 1e-8);
        assert!((air.specific_heat - 1005.0).abs() < 1.0);
        assert!((air.thermal_conductivity - 0.0262).abs() < 1e-5);
        assert!((air.reference_temperature - 293.15).abs() < 1e-10);
        assert!((air.reference_pressure - 101325.0).abs() < 1.0);
    }

    #[test]
    fn test_water_constructor() {
        let water = Fluid::water();
        assert_eq!(water.name, "Water");
        assert_eq!(water.fluid_type, FluidType::Water);
        assert!(!water.is_compressible);
        assert!((water.density - 998.2).abs() < 0.1);
        assert!((water.dynamic_viscosity - 1.002e-3).abs() < 1e-7);
        assert!((water.specific_heat - 4182.0).abs() < 1.0);
        assert!((water.thermal_conductivity - 0.6).abs() < 1e-5);
    }

    #[test]
    fn test_air_density_at_stp() {
        // Air density at STP (273.15 K, 101325 Pa) should be ~1.292 kg/m³
        let air = Fluid::air();
        let rho = air.density_at(273.15, 101325.0).expect("valid inputs");
        assert!(
            (rho - 1.292).abs() < 0.01,
            "air density at STP = {rho}, expected ~1.292 kg/m³"
        );
    }

    #[test]
    fn test_air_density_at_20c() {
        let air = Fluid::air();
        let rho = air.density_at(293.15, 101325.0).expect("valid inputs");
        assert!(
            (rho - 1.204).abs() < 0.01,
            "air density at 20°C = {rho}, expected ~1.204 kg/m³"
        );
    }

    #[test]
    fn test_water_density_incompressible() {
        // Water density should return reference value regardless of T, p
        let water = Fluid::water();
        let rho = water.density_at(350.0, 200000.0).expect("valid inputs");
        assert!(
            (rho - 998.2).abs() < 0.01,
            "water density = {rho}, expected 998.2"
        );
    }

    #[test]
    fn test_air_viscosity_sutherland() {
        // Air viscosity at 20°C via Sutherland's law gives ~1.813e-5 Pa·s
        let air = Fluid::air();
        let mu = air.viscosity_at(293.15).expect("valid temperature");
        assert!(
            (mu - 1.813e-5).abs() < 1.0e-7,
            "air viscosity at 20°C = {mu}, expected ~1.813e-5"
        );
    }

    #[test]
    fn test_water_viscosity_constant() {
        // Water viscosity should return reference value
        let water = Fluid::water();
        let mu = water.viscosity_at(350.0).expect("valid temperature");
        assert!(
            (mu - 1.002e-3).abs() < 1e-10,
            "water viscosity = {mu}, expected 1.002e-3"
        );
    }

    #[test]
    fn test_kinematic_viscosity_air() {
        let air = Fluid::air();
        let nu = air.kinematic_viscosity();
        let expected = air.dynamic_viscosity / air.density;
        assert!(
            (nu - expected).abs() < 1e-15,
            "kinematic viscosity = {nu}, expected = {expected}"
        );
        // nu for air at 20°C: 1.813e-5 / 1.204 ≈ 1.506e-5 m²/s
        assert!(
            (nu - 1.506e-5).abs() < 1e-7,
            "kinematic viscosity = {nu}, expected ~1.506e-5 m²/s"
        );
    }

    #[test]
    fn test_kinematic_viscosity_water() {
        let water = Fluid::water();
        let nu = water.kinematic_viscosity();
        let expected = water.dynamic_viscosity / water.density;
        assert!(
            (nu - expected).abs() < 1e-15,
            "kinematic viscosity = {nu}, expected = {expected}"
        );
        // nu for water at 20°C should be ~1.004e-6 m²/s
        assert!(
            (nu - 1.004e-6).abs() < 1e-8,
            "kinematic viscosity = {nu}, expected ~1.004e-6 m²/s"
        );
    }

    #[test]
    fn test_air_density_invalid_temperature() {
        let air = Fluid::air();
        let result = air.density_at(0.0, 101325.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_air_viscosity_invalid_temperature() {
        let air = Fluid::air();
        let result = air.viscosity_at(-10.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_thermal_conductivity_polynomial() {
        let mut air = Fluid::air();
        // k = 0.01 + 2.0e-5 * T  (arbitrary test coefficients)
        air.set_k_polynomial(vec![0.01, 2.0e-5]);
        let k = air.thermal_conductivity_at(300.0).expect("valid");
        let expected = 0.01 + 2.0e-5 * 300.0;
        assert!((k - expected).abs() < 1e-15);
    }

    #[test]
    fn test_specific_heat_polynomial() {
        let mut air = Fluid::air();
        // cp = 990.0 + 0.05 * T  (arbitrary test coefficients)
        air.set_cp_polynomial(vec![990.0, 0.05]);
        let cp = air.specific_heat_at(300.0).expect("valid");
        let expected = 990.0 + 0.05 * 300.0;
        assert!((cp - expected).abs() < 1e-15);
    }

    #[test]
    fn test_thermal_conductivity_no_polynomial() {
        let air = Fluid::air();
        let k = air.thermal_conductivity_at(300.0).expect("valid");
        assert!((k - 0.0262).abs() < 1e-10);
    }

    #[test]
    fn test_boussinesq_source_water() {
        let water = Fluid::water();
        // At T=350 K, T_ref=293.15 K, g=9.81 m/s²
        let source = water.boussinesq_source(350.0, 9.81);
        let expected = 998.2 * 2.07e-4 * (350.0 - 293.15) * 9.81;
        assert!(
            (source - expected).abs() < 1e-5,
            "buoyancy source = {source}, expected = {expected}"
        );
    }

    #[test]
    fn test_boussinesq_source_at_ref_temp() {
        let water = Fluid::water();
        let source = water.boussinesq_source(293.15, 9.81);
        assert!(source.abs() < 1e-15);
    }

    #[test]
    fn test_fluid_clone() {
        let air = Fluid::air();
        let air_clone = air.clone();
        assert_eq!(air_clone.name, air.name);
        assert_eq!(air_clone.fluid_type, air.fluid_type);
        assert_eq!(air_clone.density, air.density);
    }

    #[test]
    fn test_fluid_debug() {
        let air = Fluid::air();
        let debug_str = format!("{air:?}");
        assert!(debug_str.contains("Air"));
    }
}
