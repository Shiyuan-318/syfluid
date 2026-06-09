// Copyright (c) 2026 Shiyuan. All rights reserved.
// SPDX-License-Identifier: MIT

//! 3D symmetric tensor operations for CFD stress and strain computations.
//!
//! Provides [`Tensor3D`] for representing symmetric second-order tensors in
//! three dimensions. Only the six independent components (xx, yy, zz, xy,
//! xz, yz) are stored, since symmetry implies `xy == yx`, `xz == zx`,
//! and `yz == zy`.

use std::fmt;

use super::vector::Vector3D;

// ---------------------------------------------------------------------------
// Tensor3D
// ---------------------------------------------------------------------------

/// A symmetric second-order tensor in three dimensions.
///
/// The six independent components are stored explicitly. Off-diagonal
/// components are stored with the convention that `xy == yx`, `xz == zx`,
/// and `yz == zy`.
///
/// # Examples
///
/// ```
/// use syfluid::geometry::tensor::Tensor3D;
///
/// let t = Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5);
/// assert_eq!(t.xx, 1.0);
/// assert_eq!(t.trace(), 6.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tensor3D {
    /// (1,1) component.
    pub xx: f64,
    /// (2,2) component.
    pub yy: f64,
    /// (3,3) component.
    pub zz: f64,
    /// (1,2) = (2,1) component.
    pub xy: f64,
    /// (1,3) = (3,1) component.
    pub xz: f64,
    /// (2,3) = (3,2) component.
    pub yz: f64,
}

impl Tensor3D {
    // -----------------------------------------------------------------------
    // Constructors
    // -----------------------------------------------------------------------

    /// Creates a new symmetric tensor from its six independent components.
    ///
    /// The arguments are ordered as the three diagonal entries followed by
    /// the three upper off-diagonal entries: `xx, yy, zz, xy, xz, yz`.
    #[inline]
    pub const fn new(xx: f64, yy: f64, zz: f64, xy: f64, xz: f64, yz: f64) -> Self {
        Self { xx, yy, zz, xy, xz, yz }
    }

    /// Returns the zero tensor (all components equal to zero).
    #[inline]
    pub const fn zero() -> Self {
        Self::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    }

    /// Returns the identity tensor (`I` with `xx = yy = zz = 1` and
    /// off-diagonal entries zero).
    #[inline]
    pub const fn identity() -> Self {
        Self::new(1.0, 1.0, 1.0, 0.0, 0.0, 0.0)
    }

    /// Creates a diagonal tensor from a [`Vector3D`].
    ///
    /// The off-diagonal entries are set to zero.
    #[inline]
    pub fn from_diagonal(d: &Vector3D) -> Self {
        Self::new(d.x, d.y, d.z, 0.0, 0.0, 0.0)
    }

    // -----------------------------------------------------------------------
    // Core operations
    // -----------------------------------------------------------------------

    /// Returns the trace (sum of diagonal entries).
    ///
    /// `tr(T) = T_xx + T_yy + T_zz`
    ///
    /// # Examples
    ///
    /// ```
    /// use syfluid::geometry::tensor::Tensor3D;
    ///
    /// let t = Tensor3D::new(1.0, 2.0, 3.0, 0.0, 0.0, 0.0);
    /// assert_eq!(t.trace(), 6.0);
    /// ```
    #[inline]
    pub fn trace(&self) -> f64 {
        self.xx + self.yy + self.zz
    }

    /// Returns the determinant of the tensor.
    ///
    /// For a symmetric 3×3 matrix the determinant is:
    ///
    /// ```text
    /// det = xx·yy·zz + 2·xy·xz·yz - xx·yz² - yy·xz² - zz·xy²
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use syfluid::geometry::tensor::Tensor3D;
    ///
    /// let t = Tensor3D::identity();
    /// assert!((t.determinant() - 1.0).abs() < 1e-12);
    /// ```
    pub fn determinant(&self) -> f64 {
        self.xx * self.yy * self.zz
            + 2.0 * self.xy * self.xz * self.yz
            - self.xx * self.yz * self.yz
            - self.yy * self.xz * self.xz
            - self.zz * self.xy * self.xy
    }

    /// Computes the double-dot (Frobenius inner) product with `other`.
    ///
    /// `T:U = Σ_i Σ_j T_ij · U_ij`
    ///
    /// For symmetric tensors this expands to:
    ///
    /// ```text
    /// T:U = xx·U_xx + yy·U_yy + zz·U_zz
    ///     + 2·(xy·U_xy + xz·U_xz + yz·U_yz)
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use syfluid::geometry::tensor::Tensor3D;
    ///
    /// let a = Tensor3D::identity();
    /// let b = Tensor3D::new(1.0, 2.0, 3.0, 0.0, 0.0, 0.0);
    /// assert!((a.double_dot(&b) - 6.0).abs() < 1e-12);
    /// ```
    pub fn double_dot(&self, other: &Self) -> f64 {
        self.xx * other.xx
            + self.yy * other.yy
            + self.zz * other.zz
            + 2.0 * (self.xy * other.xy + self.xz * other.xz + self.yz * other.yz)
    }

    /// Returns the Frobenius norm.
    ///
    /// `‖T‖_F = √(T:T)`
    #[inline]
    pub fn frobenius_norm(&self) -> f64 {
        self.double_dot(self).sqrt()
    }

    /// Returns the deviatoric part of the tensor.
    ///
    /// `T_dev = T - (tr(T)/3) · I`
    pub fn deviatoric(&self) -> Self {
        let third_trace = self.trace() / 3.0;
        Self::new(
            self.xx - third_trace,
            self.yy - third_trace,
            self.zz - third_trace,
            self.xy,
            self.xz,
            self.yz,
        )
    }

    /// Returns the hydrostatic (spherical) part of the tensor.
    ///
    /// `T_vol = (tr(T)/3) · I`
    pub fn hydrostatic(&self) -> Self {
        let third_trace = self.trace() / 3.0;
        Self::new(third_trace, third_trace, third_trace, 0.0, 0.0, 0.0)
    }

    /// Multiplies the tensor by a vector (matrix-vector product).
    ///
    /// Returns `T · v`.
    pub fn mul_vector(&self, v: &Vector3D) -> Vector3D {
        Vector3D::new(
            self.xx * v.x + self.xy * v.y + self.xz * v.z,
            self.xy * v.x + self.yy * v.y + self.yz * v.z,
            self.xz * v.x + self.yz * v.y + self.zz * v.z,
        )
    }

    /// Returns the symmetric part of `self + other^T`, which for two
    /// symmetric tensors is simply `self + other`.
    pub fn add_symmetric(&self, other: &Self) -> Self {
        *self + *other
    }

    /// Scales the tensor by a scalar (component-wise multiplication).
    #[inline]
    pub fn scale(&self, s: f64) -> Self {
        Self::new(
            self.xx * s,
            self.yy * s,
            self.zz * s,
            self.xy * s,
            self.xz * s,
            self.yz * s,
        )
    }
}

// ---------------------------------------------------------------------------
// Operator overloads
// ---------------------------------------------------------------------------

impl std::ops::Add for Tensor3D {
    type Output = Self;

    /// Component-wise addition.
    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self::new(
            self.xx + rhs.xx,
            self.yy + rhs.yy,
            self.zz + rhs.zz,
            self.xy + rhs.xy,
            self.xz + rhs.xz,
            self.yz + rhs.yz,
        )
    }
}

impl std::ops::AddAssign for Tensor3D {
    /// Component-wise addition assignment.
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.xx += rhs.xx;
        self.yy += rhs.yy;
        self.zz += rhs.zz;
        self.xy += rhs.xy;
        self.xz += rhs.xz;
        self.yz += rhs.yz;
    }
}

impl std::ops::Sub for Tensor3D {
    type Output = Self;

    /// Component-wise subtraction.
    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(
            self.xx - rhs.xx,
            self.yy - rhs.yy,
            self.zz - rhs.zz,
            self.xy - rhs.xy,
            self.xz - rhs.xz,
            self.yz - rhs.yz,
        )
    }
}

impl std::ops::SubAssign for Tensor3D {
    /// Component-wise subtraction assignment.
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.xx -= rhs.xx;
        self.yy -= rhs.yy;
        self.zz -= rhs.zz;
        self.xy -= rhs.xy;
        self.xz -= rhs.xz;
        self.yz -= rhs.yz;
    }
}

impl std::ops::Mul<f64> for Tensor3D {
    type Output = Self;

    /// Scalar multiplication (tensor * scalar).
    #[inline]
    fn mul(self, scalar: f64) -> Self::Output {
        self.scale(scalar)
    }
}

impl std::ops::Mul<Tensor3D> for f64 {
    type Output = Tensor3D;

    /// Scalar multiplication (scalar * tensor).
    #[inline]
    fn mul(self, t: Tensor3D) -> Self::Output {
        t * self
    }
}

impl std::ops::MulAssign<f64> for Tensor3D {
    /// Scalar multiplication assignment.
    #[inline]
    fn mul_assign(&mut self, scalar: f64) {
        self.xx *= scalar;
        self.yy *= scalar;
        self.zz *= scalar;
        self.xy *= scalar;
        self.xz *= scalar;
        self.yz *= scalar;
    }
}

impl std::ops::Neg for Tensor3D {
    type Output = Self;

    /// Unary negation.
    #[inline]
    fn neg(self) -> Self::Output {
        Self::new(-self.xx, -self.yy, -self.zz, -self.xy, -self.xz, -self.yz)
    }
}

// ---------------------------------------------------------------------------
// Display
// ---------------------------------------------------------------------------

impl fmt::Display for Tensor3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "[{:.6}, {:.6}, {:.6}]",
            self.xx, self.xy, self.xz
        )?;
        writeln!(
            f,
            "[{:.6}, {:.6}, {:.6}]",
            self.xy, self.yy, self.yz
        )?;
        write!(
            f,
            "[{:.6}, {:.6}, {:.6}]",
            self.xz, self.yz, self.zz
        )
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_and_accessors() {
        let t = Tensor3D::new(1.0, 2.0, 3.0, 0.5, -0.1, 0.4);
        assert_eq!(t.xx, 1.0);
        assert_eq!(t.yy, 2.0);
        assert_eq!(t.zz, 3.0);
        assert_eq!(t.xy, 0.5);
        assert_eq!(t.xz, -0.1);
        assert_eq!(t.yz, 0.4);
    }

    #[test]
    fn test_zero() {
        let t = Tensor3D::zero();
        assert_eq!(t, Tensor3D::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn test_identity() {
        let t = Tensor3D::identity();
        assert_eq!(t.xx, 1.0);
        assert_eq!(t.yy, 1.0);
        assert_eq!(t.zz, 1.0);
        assert_eq!(t.xy, 0.0);
        assert_eq!(t.xz, 0.0);
        assert_eq!(t.yz, 0.0);
    }

    #[test]
    fn test_from_diagonal() {
        let d = Vector3D::new(1.0, 2.0, 3.0);
        let t = Tensor3D::from_diagonal(&d);
        assert_eq!(t.xx, 1.0);
        assert_eq!(t.yy, 2.0);
        assert_eq!(t.zz, 3.0);
        assert_eq!(t.xy, 0.0);
        assert_eq!(t.xz, 0.0);
        assert_eq!(t.yz, 0.0);
    }

    #[test]
    fn test_trace() {
        let t = Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5);
        assert_eq!(t.trace(), 6.0);
    }

    #[test]
    fn test_trace_identity() {
        assert_eq!(Tensor3D::identity().trace(), 3.0);
    }

    #[test]
    fn test_determinant_identity() {
        let det = Tensor3D::identity().determinant();
        assert!((det - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_determinant_diagonal() {
        let t = Tensor3D::new(2.0, 3.0, 4.0, 0.0, 0.0, 0.0);
        assert!((t.determinant() - 24.0).abs() < 1e-12);
    }

    #[test]
    fn test_determinant_with_off_diagonal() {
        // det = xx*yy*zz + 2*xy*xz*yz - xx*yz^2 - yy*xz^2 - zz*xy^2
        //     = 1*2*3 + 2*1*1*1 - 1*1 - 2*1 - 3*1
        //     = 6 + 2 - 1 - 2 - 3 = 2
        let t = Tensor3D::new(1.0, 2.0, 3.0, 1.0, 1.0, 1.0);
        assert!((t.determinant() - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_double_dot_identity() {
        let a = Tensor3D::identity();
        let b = Tensor3D::new(1.0, 2.0, 3.0, 0.0, 0.0, 0.0);
        // I:A = 1*1 + 1*2 + 1*3 + 2*(0+0+0) = 6
        assert!((a.double_dot(&b) - 6.0).abs() < 1e-12);
    }

    #[test]
    fn test_double_dot_self() {
        let t = Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5);
        let dd = t.double_dot(&t);
        // xx^2 + yy^2 + zz^2 + 2*(xy^2 + xz^2 + yz^2)
        // = 1 + 4 + 9 + 2*(0.25 + 0 + 0.25) = 14 + 1 = 15
        assert!((dd - 15.0).abs() < 1e-12);
    }

    #[test]
    fn test_double_dot_commutative() {
        let a = Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5);
        let b = Tensor3D::new(2.0, 1.0, 0.0, 1.0, 0.5, 0.0);
        assert!((a.double_dot(&b) - b.double_dot(&a)).abs() < 1e-12);
    }

    #[test]
    fn test_frobenius_norm() {
        let t = Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5);
        // T:T = 15, so norm = sqrt(15)
        let expected = 15.0_f64.sqrt();
        assert!((t.frobenius_norm() - expected).abs() < 1e-12);
    }

    #[test]
    fn test_deviatoric_trace_is_zero() {
        let t = Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5);
        let dev = t.deviatoric();
        assert!(dev.trace().abs() < 1e-12);
    }

    #[test]
    fn test_deviatoric_preserves_off_diagonal() {
        let t = Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5);
        let dev = t.deviatoric();
        assert_eq!(dev.xy, 0.5);
        assert_eq!(dev.xz, 0.0);
        assert_eq!(dev.yz, -0.5);
    }

    #[test]
    fn test_hydrostatic() {
        let t = Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5);
        let hydro = t.hydrostatic();
        assert!((hydro.xx - 2.0).abs() < 1e-12);
        assert!((hydro.yy - 2.0).abs() < 1e-12);
        assert!((hydro.zz - 2.0).abs() < 1e-12);
        assert_eq!(hydro.xy, 0.0);
        assert_eq!(hydro.xz, 0.0);
        assert_eq!(hydro.yz, 0.0);
    }

    #[test]
    fn test_deviatoric_plus_hydrostatic() {
        let t = Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5);
        let reconstructed = t.deviatoric() + t.hydrostatic();
        assert!((reconstructed.xx - t.xx).abs() < 1e-12);
        assert!((reconstructed.yy - t.yy).abs() < 1e-12);
        assert!((reconstructed.zz - t.zz).abs() < 1e-12);
        assert!((reconstructed.xy - t.xy).abs() < 1e-12);
        assert!((reconstructed.xz - t.xz).abs() < 1e-12);
        assert!((reconstructed.yz - t.yz).abs() < 1e-12);
    }

    #[test]
    fn test_mul_vector_identity() {
        let t = Tensor3D::identity();
        let v = Vector3D::new(1.0, 2.0, 3.0);
        let result = t.mul_vector(&v);
        assert!((result.x - 1.0).abs() < 1e-12);
        assert!((result.y - 2.0).abs() < 1e-12);
        assert!((result.z - 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_mul_vector_diagonal() {
        let t = Tensor3D::from_diagonal(&Vector3D::new(2.0, 3.0, 4.0));
        let v = Vector3D::new(1.0, 1.0, 1.0);
        let result = t.mul_vector(&v);
        assert!((result.x - 2.0).abs() < 1e-12);
        assert!((result.y - 3.0).abs() < 1e-12);
        assert!((result.z - 4.0).abs() < 1e-12);
    }

    #[test]
    fn test_mul_vector_general() {
        let t = Tensor3D::new(1.0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let v = Vector3D::new(1.0, 2.0, 3.0);
        let result = t.mul_vector(&v);
        // [1 1 0] [1]   [3]
        // [1 0 0] [2] = [1]
        // [0 0 0] [3]   [0]
        assert!((result.x - 3.0).abs() < 1e-12);
        assert!((result.y - 1.0).abs() < 1e-12);
        assert!((result.z - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_add() {
        let a = Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5);
        let b = Tensor3D::new(4.0, 5.0, 6.0, 1.0, 0.5, 0.0);
        let c = a + b;
        assert_eq!(c, Tensor3D::new(5.0, 7.0, 9.0, 1.5, 0.5, -0.5));
    }

    #[test]
    fn test_sub() {
        let a = Tensor3D::new(5.0, 7.0, 9.0, 1.5, 0.5, -0.5);
        let b = Tensor3D::new(4.0, 5.0, 6.0, 1.0, 0.5, 0.0);
        assert_eq!(a - b, Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5));
    }

    #[test]
    fn test_scalar_mul() {
        let t = Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5);
        let scaled = t * 2.0;
        assert_eq!(scaled, Tensor3D::new(2.0, 4.0, 6.0, 1.0, 0.0, -1.0));
        assert_eq!(2.0 * t, scaled);
    }

    #[test]
    fn test_neg() {
        let t = Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5);
        assert_eq!(-t, Tensor3D::new(-1.0, -2.0, -3.0, -0.5, 0.0, 0.5));
    }

    #[test]
    fn test_display() {
        let t = Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5);
        let s = format!("{t}");
        assert!(s.contains("1.0"));
        assert!(s.contains("2.0"));
        assert!(s.contains("3.0"));
    }

    #[test]
    fn test_scale() {
        let t = Tensor3D::new(1.0, 2.0, 3.0, 0.5, 0.0, -0.5);
        let s = t.scale(3.0);
        assert_eq!(s, Tensor3D::new(3.0, 6.0, 9.0, 1.5, 0.0, -1.5));
    }
}
