//! Mesh node representation.
//!
//! A [`Node`] represents a point in 3D space that is a vertex of the
//! computational mesh. Each node stores its global index and Cartesian
//! coordinates.

/// A mesh vertex with a global index and 3D Cartesian coordinates.
///
/// Nodes are the most primitive building block of a mesh. They are
/// referenced by [`Face`](crate::mesh::Face) and
/// [`Cell`](crate::mesh::Cell) through index arrays.
///
/// # Examples
///
/// ```
/// use syfluid::mesh::Node;
///
/// let node = Node {
///     index: 0,
///     coords: [1.0, 2.0, 3.0],
/// };
/// assert_eq!(node.index, 0);
/// assert_eq!(node.coords[1], 2.0);
/// ```
#[derive(Debug, Clone)]
pub struct Node {
    /// Global index of this node in the mesh.
    pub index: usize,
    /// Cartesian coordinates `(x, y, z)`. For 2D meshes `z` is zero.
    pub coords: [f64; 3],
}

impl Node {
    /// Constructs a new node with the given index and coordinates.
    ///
    /// # Arguments
    ///
    /// * `index` - Global node index.
    /// * `coords` - Cartesian coordinates as `[x, y, z]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use syfluid::mesh::Node;
    ///
    /// let node = Node::new(5, [0.1, 0.2, 0.0]);
    /// assert_eq!(node.index, 5);
    /// ```
    pub fn new(index: usize, coords: [f64; 3]) -> Self {
        Self { index, coords }
    }

    /// Returns the squared Euclidean distance to another node.
    ///
    /// This avoids a square root and is useful for comparisons.
    pub fn distance_squared_to(&self, other: &Node) -> f64 {
        let dx = self.coords[0] - other.coords[0];
        let dy = self.coords[1] - other.coords[1];
        let dz = self.coords[2] - other.coords[2];
        dx * dx + dy * dy + dz * dz
    }

    /// Returns the Euclidean distance to another node.
    pub fn distance_to(&self, other: &Node) -> f64 {
        self.distance_squared_to(other).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_node_new() {
        let node = Node::new(42, [1.0, 2.0, 3.0]);
        assert_eq!(node.index, 42);
        assert_eq!(node.coords, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_node_distance() {
        let a = Node::new(0, [0.0, 0.0, 0.0]);
        let b = Node::new(1, [3.0, 4.0, 0.0]);
        assert!((a.distance_to(&b) - 5.0).abs() < 1e-12);
        assert!((a.distance_squared_to(&b) - 25.0).abs() < 1e-12);
    }

    #[test]
    fn test_node_zero_distance() {
        let a = Node::new(0, [1.0, 2.0, 3.0]);
        assert!(a.distance_to(&a).abs() < 1e-15);
    }
}
