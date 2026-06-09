//! Mesh face representation.
//!
//! A [`Face`] is a planar element that separates two cells (or one cell
//! and a boundary). It stores the owner/neighbor cell connectivity, the
//! area vector (outward normal scaled by face area), the face centroid,
//! and the indices of the nodes that compose it.

/// A mesh face connecting two cells (or a cell and a boundary).
///
/// Every face has an **owner** cell on the positive side of the face
/// normal. Interior faces also have a **neighbor** cell on the negative
/// side; boundary faces have `neighbor == None`.
///
/// The **area vector** is the outward unit normal of the face multiplied
/// by the face area magnitude. Its direction points from the owner cell
/// center toward the neighbor cell center (or outward for boundary faces).
///
/// # Examples
///
/// ```
/// use syfluid::mesh::Face;
///
/// let face = Face {
///     index: 0,
///     owner: 0,
///     neighbor: Some(1),
///     area_vector: [1.0, 0.0, 0.0],
///     center: [0.5, 0.5, 0.0],
///     node_indices: vec![0, 1, 2],
/// };
/// assert!(face.is_internal());
/// ```
#[derive(Debug, Clone)]
pub struct Face {
    /// Global index of this face in the mesh.
    pub index: usize,
    /// Index of the owner cell (on the positive side of the face normal).
    pub owner: usize,
    /// Index of the neighbor cell (on the negative side).
    ///
    /// `None` for boundary faces that have only one adjacent cell.
    pub neighbor: Option<usize>,
    /// Area vector: outward unit normal × face area magnitude.
    ///
    /// Points from owner toward neighbor for internal faces, and outward
    /// from the domain for boundary faces.
    pub area_vector: [f64; 3],
    /// Centroid of the face in Cartesian coordinates.
    pub center: [f64; 3],
    /// Indices of the nodes that define this face, in connectivity order.
    pub node_indices: Vec<usize>,
}

impl Face {
    /// Constructs a new face with the given properties.
    ///
    /// # Arguments
    ///
    /// * `index` - Global face index.
    /// * `owner` - Owner cell index.
    /// * `neighbor` - Optional neighbor cell index (`None` for boundary).
    /// * `area_vector` - Normal vector × area.
    /// * `center` - Face centroid.
    /// * `node_indices` - Node connectivity.
    pub fn new(
        index: usize,
        owner: usize,
        neighbor: Option<usize>,
        area_vector: [f64; 3],
        center: [f64; 3],
        node_indices: Vec<usize>,
    ) -> Self {
        Self {
            index,
            owner,
            neighbor,
            area_vector,
            center,
            node_indices,
        }
    }

    /// Returns `true` if this face is an internal face (has both owner and neighbor).
    pub fn is_internal(&self) -> bool {
        self.neighbor.is_some()
    }

    /// Returns `true` if this face is a boundary face (has no neighbor).
    pub fn is_boundary(&self) -> bool {
        self.neighbor.is_none()
    }

    /// Returns the magnitude of the face area.
    pub fn area(&self) -> f64 {
        let [ax, ay, az] = self.area_vector;
        (ax * ax + ay * ay + az * az).sqrt()
    }

    /// Returns the unit normal vector of the face.
    ///
    /// If the area is zero (degenerate face), returns `[0.0, 0.0, 0.0]`.
    pub fn unit_normal(&self) -> [f64; 3] {
        let area = self.area();
        if area < f64::EPSILON {
            [0.0, 0.0, 0.0]
        } else {
            let [ax, ay, az] = self.area_vector;
            [ax / area, ay / area, az / area]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_face_internal() {
        let face = Face::new(
            0,
            0,
            Some(1),
            [1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            vec![0, 1, 2],
        );
        assert!(face.is_internal());
        assert!(!face.is_boundary());
    }

    #[test]
    fn test_face_boundary() {
        let face = Face::new(
            1,
            2,
            None,
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            vec![3, 4],
        );
        assert!(!face.is_internal());
        assert!(face.is_boundary());
    }

    #[test]
    fn test_face_area() {
        let face = Face::new(
            0,
            0,
            Some(1),
            [3.0, 4.0, 0.0],
            [0.0; 3],
            vec![],
        );
        assert!((face.area() - 5.0).abs() < 1e-12);
    }

    #[test]
    fn test_face_unit_normal() {
        let face = Face::new(
            0,
            0,
            Some(1),
            [0.0, 5.0, 0.0],
            [0.0; 3],
            vec![],
        );
        let n = face.unit_normal();
        assert!((n[0] - 0.0).abs() < 1e-12);
        assert!((n[1] - 1.0).abs() < 1e-12);
        assert!((n[2] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_face_degenerate_unit_normal() {
        let face = Face::new(0, 0, None, [0.0; 3], [0.0; 3], vec![]);
        let n = face.unit_normal();
        assert_eq!(n, [0.0, 0.0, 0.0]);
    }
}
