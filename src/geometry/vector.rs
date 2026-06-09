// Copyright (c) 2026 Shiyuan. All rights reserved.
// SPDX-License-Identifier: MIT

//! 3D vector operations for CFD geometry.
//!
//! Provides [`Vector3D`] for representing three-dimensional vectors with
//! common linear-algebra operations (addition, subtraction, scalar
//! multiplication, dot product, cross product, norm, normalization, and
//! distance). [`Point3D`] is a type alias for [`Vector3D`] when used to
//! represent spatial positions.

use std::fmt;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Error returned when an operation cannot be performed on a zero vector.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum VectorError {
    /// Tried to normalize a vector whose length is zero (or within
    /// machine epsilon of zero).
    #[error("cannot normalize a zero vector")]
    ZeroVector,
}

// ---------------------------------------------------------------------------
// Vector3D
// ---------------------------------------------------------------------------

/// A three-dimensional vector with `f64` components.
///
/// # Examples
///
/// ```
/// use syfluid::geometry::vector::Vector3D;
///
/// let v = Vector3D::new(1.0, 2.0, 3.0);
/// assert_eq!(v.x, 1.0);
/// assert_eq!(v.y, 2.0);
/// assert_eq!(v.z, 3.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vector3D {
    /// x-component.
    pub x: f64,
    /// y-component.
    pub y: f64,
    /// z-component.
    pub z: f64,
}

impl Vector3D {
    // -----------------------------------------------------------------------
    // Constructors
    // -----------------------------------------------------------------------

    /// Creates a new vector from its three components.
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// Returns the zero vector `(0, 0, 0)`.
    #[inline]
    pub const fn zero() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }

    /// Returns the unit vector along the x-axis `(1, 0, 0)`.
    #[inline]
    pub const fn unit_x() -> Self {
        Self::new(1.0, 0.0, 0.0)
    }

    /// Returns the unit vector along the y-axis `(0, 1, 0)`.
    #[inline]
    pub const fn unit_y() -> Self {
        Self::new(0.0, 1.0, 0.0)
    }

    /// Returns the unit vector along the z-axis `(0, 0, 1)`.
    #[inline]
    pub const fn unit_z() -> Self {
        Self::new(0.0, 0.0, 1.0)
    }

    // -----------------------------------------------------------------------
    // Conversions to / from nalgebra
    // -----------------------------------------------------------------------

    /// Converts this vector into a `nalgebra::Vector3<f64>`.
    #[inline]
    pub fn to_na(&self) -> nalgebra::Vector3<f64> {
        nalgebra::Vector3::new(self.x, self.y, self.z)
    }

    /// Creates a [`Vector3D`] from a `nalgebra::Vector3<f64>`.
    #[inline]
    pub fn from_na(v: &nalgebra::Vector3<f64>) -> Self {
        Self::new(v.x, v.y, v.z)
    }

    // -----------------------------------------------------------------------
    // Core operations
    // -----------------------------------------------------------------------

    /// Computes the dot (inner) product with `other`.
    ///
    /// # Examples
    ///
    /// ```
    /// use syfluid::geometry::vector::Vector3D;
    ///
    /// let a = Vector3D::new(1.0, 2.0, 3.0);
    /// let b = Vector3D::new(4.0, 5.0, 6.0);
    /// assert_eq!(a.dot(&b), 32.0);
    /// ```
    #[inline]
    pub fn dot(&self, other: &Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Computes the cross (outer) product with `other`.
    ///
    /// Returns `self × other`.
    ///
    /// # Examples
    ///
    /// ```
    /// use syfluid::geometry::vector::Vector3D;
    ///
    /// let a = Vector3D::new(1.0, 0.0, 0.0);
    /// let b = Vector3D::new(0.0, 1.0, 0.0);
    /// let c = a.cross(&b);
    /// assert_eq!(c, Vector3D::new(0.0, 0.0, 1.0));
    /// ```
    #[inline]
    pub fn cross(&self, other: &Self) -> Self {
        Self::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }

    /// Returns the Euclidean norm (length) of the vector.
    ///
    /// # Examples
    ///
    /// ```
    /// use syfluid::geometry::vector::Vector3D;
    ///
    /// let v = Vector3D::new(3.0, 4.0, 0.0);
    /// assert_eq!(v.norm(), 5.0);
    /// ```
    #[inline]
    pub fn norm(&self) -> f64 {
        self.dot(self).sqrt()
    }

    /// Returns the squared Euclidean norm (avoids a square root).
    #[inline]
    pub fn norm_squared(&self) -> f64 {
        self.dot(self)
    }

    /// Returns the unit vector in the same direction as `self`.
    ///
    /// # Errors
    ///
    /// Returns [`VectorError::ZeroVector`] if the vector has zero length.
    ///
    /// # Examples
    ///
    /// ```
    /// use syfluid::geometry::vector::Vector3D;
    ///
    /// let v = Vector3D::new(3.0, 4.0, 0.0);
    /// let n = v.normalize().unwrap();
    /// assert!((n.x - 0.6).abs() < 1e-12);
    /// assert!((n.y - 0.8).abs() < 1e-12);
    /// assert!((n.z).abs() < 1e-12);
    /// ```
    pub fn normalize(&self) -> Result<Self, VectorError> {
        let len = self.norm();
        if len < f64::EPSILON {
            return Err(VectorError::ZeroVector);
        }
        Ok(*self / len)
    }

    /// Computes the Euclidean distance to `other`.
    ///
    /// # Examples
    ///
    /// ```
    /// use syfluid::geometry::vector::Vector3D;
    ///
    /// let a = Vector3D::new(1.0, 2.0, 3.0);
    /// let b = Vector3D::new(4.0, 6.0, 3.0);
    /// assert!((a.distance(&b) - 5.0).abs() < 1e-12);
    /// ```
    #[inline]
    pub fn distance(&self, other: &Self) -> f64 {
        (*self - *other).norm()
    }

    /// Returns the component-wise absolute value.
    #[inline]
    pub fn abs(&self) -> Self {
        Self::new(self.x.abs(), self.y.abs(), self.z.abs())
    }

    /// Returns the component-wise minimum of this vector and `other`.
    #[inline]
    pub fn component_min(&self, other: &Self) -> Self {
        Self::new(
            self.x.min(other.x),
            self.y.min(other.y),
            self.z.min(other.z),
        )
    }

    /// Returns the component-wise maximum of this vector and `other`.
    #[inline]
    pub fn component_max(&self, other: &Self) -> Self {
        Self::new(
            self.x.max(other.x),
            self.y.max(other.y),
            self.z.max(other.z),
        )
    }
}

// ---------------------------------------------------------------------------
// Operator overloads
// ---------------------------------------------------------------------------

impl std::ops::Add for Vector3D {
    type Output = Self;

    /// Component-wise addition.
    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl std::ops::AddAssign for Vector3D {
    /// Component-wise addition assignment.
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl std::ops::Sub for Vector3D {
    type Output = Self;

    /// Component-wise subtraction.
    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl std::ops::SubAssign for Vector3D {
    /// Component-wise subtraction assignment.
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl std::ops::Mul<f64> for Vector3D {
    type Output = Self;

    /// Scalar multiplication (vector * scalar).
    #[inline]
    fn mul(self, scalar: f64) -> Self::Output {
        Self::new(self.x * scalar, self.y * scalar, self.z * scalar)
    }
}

impl std::ops::Mul<Vector3D> for f64 {
    type Output = Vector3D;

    /// Scalar multiplication (scalar * vector).
    #[inline]
    fn mul(self, v: Vector3D) -> Self::Output {
        v * self
    }
}

impl std::ops::MulAssign<f64> for Vector3D {
    /// Scalar multiplication assignment.
    #[inline]
    fn mul_assign(&mut self, scalar: f64) {
        self.x *= scalar;
        self.y *= scalar;
        self.z *= scalar;
    }
}

impl std::ops::Div<f64> for Vector3D {
    type Output = Self;

    /// Scalar division.
    #[inline]
    fn div(self, scalar: f64) -> Self::Output {
        Self::new(self.x / scalar, self.y / scalar, self.z / scalar)
    }
}

impl std::ops::DivAssign<f64> for Vector3D {
    /// Scalar division assignment.
    #[inline]
    fn div_assign(&mut self, scalar: f64) {
        self.x /= scalar;
        self.y /= scalar;
        self.z /= scalar;
    }
}

impl std::ops::Neg for Vector3D {
    type Output = Self;

    /// Unary negation.
    #[inline]
    fn neg(self) -> Self::Output {
        Self::new(-self.x, -self.y, -self.z)
    }
}

// ---------------------------------------------------------------------------
// Display
// ---------------------------------------------------------------------------

impl fmt::Display for Vector3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({:.6}, {:.6}, {:.6})", self.x, self.y, self.z)
    }
}

// ---------------------------------------------------------------------------
// Type alias
// ---------------------------------------------------------------------------

/// A point in three-dimensional space.
///
/// This is semantically a position rather than a direction. The underlying
/// representation is identical to [`Vector3D`].
pub type Point3D = Vector3D;

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_and_accessors() {
        let v = Vector3D::new(1.0, 2.0, 3.0);
        assert_eq!(v.x, 1.0);
        assert_eq!(v.y, 2.0);
        assert_eq!(v.z, 3.0);
    }

    #[test]
    fn test_zero() {
        let v = Vector3D::zero();
        assert_eq!(v, Vector3D::new(0.0, 0.0, 0.0));
    }

    #[test]
    fn test_unit_vectors() {
        assert_eq!(Vector3D::unit_x(), Vector3D::new(1.0, 0.0, 0.0));
        assert_eq!(Vector3D::unit_y(), Vector3D::new(0.0, 1.0, 0.0));
        assert_eq!(Vector3D::unit_z(), Vector3D::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn test_add() {
        let a = Vector3D::new(1.0, 2.0, 3.0);
        let b = Vector3D::new(4.0, 5.0, 6.0);
        assert_eq!(a + b, Vector3D::new(5.0, 7.0, 9.0));
    }

    #[test]
    fn test_add_assign() {
        let mut a = Vector3D::new(1.0, 2.0, 3.0);
        a += Vector3D::new(4.0, 5.0, 6.0);
        assert_eq!(a, Vector3D::new(5.0, 7.0, 9.0));
    }

    #[test]
    fn test_sub() {
        let a = Vector3D::new(4.0, 5.0, 6.0);
        let b = Vector3D::new(1.0, 2.0, 3.0);
        assert_eq!(a - b, Vector3D::new(3.0, 3.0, 3.0));
    }

    #[test]
    fn test_sub_assign() {
        let mut a = Vector3D::new(4.0, 5.0, 6.0);
        a -= Vector3D::new(1.0, 2.0, 3.0);
        assert_eq!(a, Vector3D::new(3.0, 3.0, 3.0));
    }

    #[test]
    fn test_scalar_mul() {
        let v = Vector3D::new(1.0, 2.0, 3.0);
        assert_eq!(v * 2.0, Vector3D::new(2.0, 4.0, 6.0));
        assert_eq!(2.0 * v, Vector3D::new(2.0, 4.0, 6.0));
    }

    #[test]
    fn test_scalar_mul_assign() {
        let mut v = Vector3D::new(1.0, 2.0, 3.0);
        v *= 2.0;
        assert_eq!(v, Vector3D::new(2.0, 4.0, 6.0));
    }

    #[test]
    fn test_scalar_div() {
        let v = Vector3D::new(2.0, 4.0, 6.0);
        assert_eq!(v / 2.0, Vector3D::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn test_scalar_div_assign() {
        let mut v = Vector3D::new(2.0, 4.0, 6.0);
        v /= 2.0;
        assert_eq!(v, Vector3D::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn test_neg() {
        let v = Vector3D::new(1.0, -2.0, 3.0);
        assert_eq!(-v, Vector3D::new(-1.0, 2.0, -3.0));
    }

    #[test]
    fn test_dot_product() {
        let a = Vector3D::new(1.0, 2.0, 3.0);
        let b = Vector3D::new(4.0, 5.0, 6.0);
        // 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
        assert_eq!(a.dot(&b), 32.0);
        // dot product is commutative
        assert_eq!(b.dot(&a), 32.0);
    }

    #[test]
    fn test_dot_product_orthogonal() {
        let a = Vector3D::unit_x();
        let b = Vector3D::unit_y();
        assert_eq!(a.dot(&b), 0.0);
    }

    #[test]
    fn test_cross_product() {
        let a = Vector3D::unit_x();
        let b = Vector3D::unit_y();
        let c = a.cross(&b);
        assert_eq!(c, Vector3D::unit_z());
    }

    #[test]
    fn test_cross_product_anti_commutative() {
        let a = Vector3D::new(1.0, 2.0, 3.0);
        let b = Vector3D::new(4.0, 5.0, 6.0);
        assert_eq!(a.cross(&b), -b.cross(&a));
    }

    #[test]
    fn test_cross_product_parallel() {
        let a = Vector3D::new(1.0, 2.0, 3.0);
        let b = Vector3D::new(2.0, 4.0, 6.0);
        let c = a.cross(&b);
        assert_eq!(c, Vector3D::zero());
    }

    #[test]
    fn test_norm() {
        let v = Vector3D::new(3.0, 4.0, 0.0);
        assert!((v.norm() - 5.0).abs() < 1e-12);
    }

    #[test]
    fn test_norm_squared() {
        let v = Vector3D::new(3.0, 4.0, 0.0);
        assert!((v.norm_squared() - 25.0).abs() < 1e-12);
    }

    #[test]
    fn test_normalize() {
        let v = Vector3D::new(3.0, 4.0, 0.0);
        let n = v.normalize().expect("non-zero vector should normalize");
        assert!((n.norm() - 1.0).abs() < 1e-12);
        assert!((n.x - 0.6).abs() < 1e-12);
        assert!((n.y - 0.8).abs() < 1e-12);
    }

    #[test]
    fn test_normalize_zero_vector() {
        let v = Vector3D::zero();
        let result = v.normalize();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), VectorError::ZeroVector);
    }

    #[test]
    fn test_distance() {
        let a = Vector3D::new(1.0, 2.0, 3.0);
        let b = Vector3D::new(4.0, 6.0, 3.0);
        // sqrt((4-1)^2 + (6-2)^2 + (3-3)^2) = sqrt(9+16) = 5
        assert!((a.distance(&b) - 5.0).abs() < 1e-12);
    }

    #[test]
    fn test_distance_symmetric() {
        let a = Vector3D::new(1.0, 2.0, 3.0);
        let b = Vector3D::new(4.0, 6.0, 3.0);
        assert!((a.distance(&b) - b.distance(&a)).abs() < 1e-12);
    }

    #[test]
    fn test_display() {
        let v = Vector3D::new(1.0, 2.0, 3.0);
        let s = format!("{v}");
        assert!(s.contains("1.0"));
        assert!(s.contains("2.0"));
        assert!(s.contains("3.0"));
    }

    #[test]
    fn test_na_roundtrip() {
        let v = Vector3D::new(1.5, -2.3, 4.7);
        let na = v.to_na();
        let v2 = Vector3D::from_na(&na);
        assert_eq!(v, v2);
    }

    #[test]
    fn test_point3d_is_vector3d() {
        let p: Point3D = Vector3D::new(1.0, 2.0, 3.0);
        assert_eq!(p.x, 1.0);
    }

    #[test]
    fn test_abs() {
        let v = Vector3D::new(-1.0, 2.0, -3.0);
        assert_eq!(v.abs(), Vector3D::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn test_component_min_max() {
        let a = Vector3D::new(1.0, 5.0, 3.0);
        let b = Vector3D::new(4.0, 2.0, 6.0);
        assert_eq!(a.component_min(&b), Vector3D::new(1.0, 2.0, 3.0));
        assert_eq!(a.component_max(&b), Vector3D::new(4.0, 5.0, 6.0));
    }
}
