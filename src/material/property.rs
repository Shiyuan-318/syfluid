//! Temperature-dependent property models for SyFluid CFD solver.
//!
//! Provides models for computing fluid properties as functions of temperature
//! and pressure, including Sutherland's law for viscosity, polynomial fits
//! for thermal conductivity and specific heat, ideal gas equation of state,
//! and Boussinesq approximation for buoyancy-driven flows.
//!
//! Author: Shiyuan

use thiserror::Error;

/// Errors that can occur during property evaluation.
#[derive(Debug, Clone, Error)]
pub enum PropertyError {
    /// Temperature is below the valid range for the property model.
    #[error("temperature {temperature} K is below minimum {minimum} K for property model")]
    TemperatureTooLow {
        /// The provided temperature in Kelvin.
        temperature: f64,
        /// The minimum allowed temperature in Kelvin.
        minimum: f64,
    },

    /// Pressure is below the valid range for the property model.
    #[error("pressure {pressure} Pa is below minimum {minimum} Pa for property model")]
    PressureTooLow {
        /// The provided pressure in Pascals.
        pressure: f64,
        /// The minimum allowed pressure in Pascals.
        minimum: f64,
    },

    /// A polynomial coefficient array was empty.
    #[error("polynomial coefficients cannot be empty")]
    EmptyCoefficients,

    /// Division by zero occurred during property evaluation.
    #[error("division by zero in property evaluation: {detail}")]
    DivisionByZero {
        /// Description of where the division by zero occurred.
        detail: String,
    },
}

/// Ideal gas model with Sutherland's law for viscosity.
///
/// Computes density from the ideal gas equation of state and viscosity
/// from Sutherland's law. Suitable for air and other ideal gases at
/// moderate temperatures and pressures.
///
/// # Examples
///
/// ```
/// use syfluid::material::property::IdealGas;
///
/// let air = IdealGas::air();
/// let rho = air.density(300.0, 101325.0).expect("valid inputs");
/// assert!(rho > 0.0);
/// ```
#[derive(Debug, Clone)]
pub struct IdealGas {
    /// Specific gas constant R [J/(kg·K)].
    ///
    /// For air, R = 287.058 J/(kg·K). Related to the universal gas constant
    /// by R = R_universal / M, where M is the molar mass.
    pub specific_gas_constant: f64,

    /// Specific heat at constant pressure cp [J/(kg·K)].
    pub specific_heat_cp: f64,

    /// Reference temperature for Sutherland's law [K].
    pub reference_temperature: f64,

    /// Reference viscosity for Sutherland's law [Pa·s].
    pub sutherland_ref_viscosity: f64,

    /// Sutherland reference temperature T_ref [K].
    ///
    /// For air, T_ref = 273.15 K.
    pub sutherland_ref_temperature: f64,

    /// Sutherland constant S [K].
    ///
    /// For air, S = 110.4 K.
    pub sutherland_constant: f64,
}

impl IdealGas {
    /// Creates an ideal gas model for standard air.
    ///
    /// Uses R = 287.058 J/(kg·K), cp = 1005.0 J/(kg·K), and
    /// Sutherland parameters mu_ref = 1.716e-5 Pa·s, T_ref = 273.15 K,
    /// S = 110.4 K.
    pub fn air() -> Self {
        Self {
            specific_gas_constant: 287.058,
            specific_heat_cp: 1005.0,
            reference_temperature: 273.15,
            sutherland_ref_viscosity: 1.716e-5,
            sutherland_ref_temperature: 273.15,
            sutherland_constant: 110.4,
        }
    }

    /// Computes density from the ideal gas equation of state.
    ///
    /// rho = p / (R * T)
    ///
    /// # Errors
    ///
    /// Returns [`PropertyError::TemperatureTooLow`] if `temperature <= 0.0`.
    /// Returns [`PropertyError::PressureTooLow`] if `pressure <= 0.0`.
    pub fn density(&self, temperature: f64, pressure: f64) -> Result<f64, PropertyError> {
        if temperature <= 0.0 {
            return Err(PropertyError::TemperatureTooLow {
                temperature,
                minimum: 0.0,
            });
        }
        if pressure <= 0.0 {
            return Err(PropertyError::PressureTooLow {
                pressure,
                minimum: 0.0,
            });
        }
        Ok(pressure / (self.specific_gas_constant * temperature))
    }

    /// Computes dynamic viscosity using Sutherland's law.
    ///
    /// mu = mu_ref * (T / T_ref)^(3/2) * (T_ref + S) / (T + S)
    ///
    /// where mu_ref is the reference viscosity at T_ref, and S is the
    /// Sutherland constant.
    ///
    /// # Errors
    ///
    /// Returns [`PropertyError::TemperatureTooLow`] if `temperature <= 0.0`.
    /// Returns [`PropertyError::DivisionByZero`] if `T + S` would be zero.
    pub fn viscosity_sutherland(&self, temperature: f64) -> Result<f64, PropertyError> {
        if temperature <= 0.0 {
            return Err(PropertyError::TemperatureTooLow {
                temperature,
                minimum: 0.0,
            });
        }
        let denominator = temperature + self.sutherland_constant;
        if denominator == 0.0 {
            return Err(PropertyError::DivisionByZero {
                detail: "T + Sutherland constant equals zero".to_string(),
            });
        }
        let ratio = temperature / self.sutherland_ref_temperature;
        let mu = self.sutherland_ref_viscosity
            * ratio.powf(1.5)
            * (self.sutherland_ref_temperature + self.sutherland_constant)
            / denominator;
        Ok(mu)
    }
}

/// Evaluates a polynomial at the given temperature.
///
/// Given coefficients `[a0, a1, a2, ...]`, computes:
/// `a0 + a1*T + a2*T^2 + ...`
///
/// # Errors
///
/// Returns [`PropertyError::EmptyCoefficients`] if the coefficient slice is empty.
pub fn polynomial_evaluate(coefficients: &[f64], temperature: f64) -> Result<f64, PropertyError> {
    if coefficients.is_empty() {
        return Err(PropertyError::EmptyCoefficients);
    }
    let mut result = 0.0;
    let mut t_power = 1.0;
    for &coeff in coefficients {
        result += coeff * t_power;
        t_power *= temperature;
    }
    Ok(result)
}

/// Computes the Boussinesq buoyancy source term.
///
/// Returns `rho_ref * beta * (T - T_ref) * g`, where:
/// - `rho_ref` is the reference density [kg/m³]
/// - `beta` is the thermal expansion coefficient [1/K]
/// - `T` is the local temperature [K]
/// - `T_ref` is the reference temperature [K]
/// - `g` is the gravitational acceleration magnitude [m/s²]
///
/// The Boussinesq approximation assumes density variations are only
/// important in the buoyancy term and treats the fluid as incompressible
/// elsewhere.
pub fn boussinesq_buoyancy(
    reference_density: f64,
    thermal_expansion: f64,
    temperature: f64,
    reference_temperature: f64,
    gravity: f64,
) -> f64 {
    reference_density * thermal_expansion * (temperature - reference_temperature) * gravity
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ideal_gas_air_density_at_stp() {
        // At STP (T=273.15 K, p=101325 Pa), air density should be ~1.292 kg/m³
        // (1.225 kg/m³ is at ~15°C; at 0°C the ideal gas law gives ~1.292)
        let air = IdealGas::air();
        let rho = air.density(273.15, 101325.0).expect("valid inputs");
        let expected = 101325.0 / (287.058 * 273.15);
        assert!(
            (rho - expected).abs() < 1e-10,
            "density = {rho}, expected = {expected}"
        );
        assert!(
            (rho - 1.292).abs() < 0.01,
            "density = {rho}, expected ~1.292 kg/m³"
        );
    }

    #[test]
    fn test_ideal_gas_air_density_at_20c() {
        // At 20°C (293.15 K), standard pressure
        let air = IdealGas::air();
        let rho = air.density(293.15, 101325.0).expect("valid inputs");
        let expected = 101325.0 / (287.058 * 293.15);
        assert!(
            (rho - expected).abs() < 1e-10,
            "density = {rho}, expected = {expected}"
        );
        assert!(
            (rho - 1.204).abs() < 0.01,
            "density = {rho}, expected ~1.204 kg/m³"
        );
    }

    #[test]
    fn test_sutherland_viscosity_air_at_20c() {
        // Air viscosity at 20°C (293.15 K) computed via Sutherland's law
        // with mu_ref=1.716e-5, T_ref=273.15 K, S=110.4 K gives ~1.813e-5 Pa·s
        let air = IdealGas::air();
        let mu = air
            .viscosity_sutherland(293.15)
            .expect("valid temperature");
        // Compute expected value manually
        let t_ref = 273.15_f64;
        let mu_ref = 1.716e-5_f64;
        let s = 110.4_f64;
        let t = 293.15_f64;
        let expected = mu_ref * (t / t_ref).powf(1.5) * (t_ref + s) / (t + s);
        assert!(
            (mu - expected).abs() < 1e-20,
            "viscosity = {mu}, expected = {expected}"
        );
        assert!(
            (mu - 1.813e-5).abs() < 1.0e-7,
            "viscosity = {mu}, expected ~1.813e-5 Pa·s"
        );
    }

    #[test]
    fn test_sutherland_viscosity_air_at_ref() {
        // At T_ref = 273.15 K, viscosity should equal mu_ref
        let air = IdealGas::air();
        let mu = air
            .viscosity_sutherland(273.15)
            .expect("valid temperature");
        assert!(
            (mu - 1.716e-5).abs() < 1e-15,
            "viscosity at T_ref = {mu}, expected 1.716e-5"
        );
    }

    #[test]
    fn test_ideal_gas_density_zero_temperature() {
        let air = IdealGas::air();
        let result = air.density(0.0, 101325.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_ideal_gas_density_negative_temperature() {
        let air = IdealGas::air();
        let result = air.density(-10.0, 101325.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_ideal_gas_density_zero_pressure() {
        let air = IdealGas::air();
        let result = air.density(300.0, 0.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_sutherland_viscosity_zero_temperature() {
        let air = IdealGas::air();
        let result = air.viscosity_sutherland(0.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_polynomial_constant() {
        let result = polynomial_evaluate(&[5.0], 100.0).expect("valid");
        assert!((result - 5.0).abs() < 1e-15);
    }

    #[test]
    fn test_polynomial_linear() {
        // 2.0 + 3.0*T at T=5.0 => 2.0 + 15.0 = 17.0
        let result = polynomial_evaluate(&[2.0, 3.0], 5.0).expect("valid");
        assert!((result - 17.0).abs() < 1e-15);
    }

    #[test]
    fn test_polynomial_quadratic() {
        // 1.0 + 2.0*T + 3.0*T^2 at T=2.0 => 1 + 4 + 12 = 17
        let result = polynomial_evaluate(&[1.0, 2.0, 3.0], 2.0).expect("valid");
        assert!((result - 17.0).abs() < 1e-15);
    }

    #[test]
    fn test_polynomial_empty() {
        let result = polynomial_evaluate(&[], 100.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_boussinesq_buoyancy() {
        // rho_ref=1000, beta=2.1e-4, T=350, T_ref=300, g=9.81
        // => 1000 * 2.1e-4 * 50 * 9.81 = 103.005
        let result = boussinesq_buoyancy(1000.0, 2.1e-4, 350.0, 300.0, 9.81);
        let expected = 1000.0 * 2.1e-4 * 50.0 * 9.81;
        assert!(
            (result - expected).abs() < 1e-10,
            "buoyancy = {result}, expected = {expected}"
        );
    }

    #[test]
    fn test_boussinesq_buoyancy_at_ref_temp() {
        // At reference temperature, buoyancy should be zero
        let result = boussinesq_buoyancy(1000.0, 2.1e-4, 300.0, 300.0, 9.81);
        assert!((result).abs() < 1e-15);
    }
}
