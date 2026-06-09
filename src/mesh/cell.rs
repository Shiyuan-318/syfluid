//! Mesh cell representation.
//!
//! A [`Cell`] is a volumetric element of the mesh. It stores its
//! geometric properties (volume, centroid), connectivity to faces and
//! neighboring cells, and the indices of the nodes that compose it.

/// A volumetric mesh cell.
///
/// Each cell is a polyhedron (or polygon in 2D) defined by its bounding
/// faces. The cell stores its volume, centroid, and index-based
/// connectivity to faces, neighbor cells, and nodes.
///
/// # Examples
///
/// ```
/// use syfluid::mesh::Cell;
///
/// let cell = Cell {
///     index: 0,
///     center: [0.5, 0.5, 0.0],
///     volume: 1.0,
///     face_indices: vec![0, 1, 2, 3],
///     neighbor_indices: vec![1, 2, 3, 4],
///     node_indices: vec![0, 1, 2, 3],
/// };
/// assert_eq!(cell.face_indices.len(), 4);
/// ```
#[derive(Debug, Clone)]
pub struct Cell {
    /// Global index of this cell in the mesh.
    pub index: usize,
    /// Centroid of the cell in Cartesian coordinates.
    pub center: [f64; 3],
    /// Volume of the cell (area for 2D meshes).
    pub volume: f64,
    /// Indices of the faces that bound this cell.
    pub face_indices: Vec<usize>,
    /// Indices of the cells that share a face with this cell.
    pub neighbor_indices: Vec<usize>,
    /// Indices of the nodes that define this cell.
    pub node_indices: Vec<usize>,
}

impl Cell {
    /// Constructs a new cell with the given properties.
    ///
    /// # Arguments
    ///
    /// * `index` - Global cell index.
    /// * `center` - Cell centroid.
    /// * `volume` - Cell volume (or area in 2D).
    /// * `face_indices` - Bounding face indices.
    /// * `neighbor_indices` - Adjacent cell indices.
    /// * `node_indices` - Node connectivity.
    pub fn new(
        index: usize,
        center: [f64; 3],
        volume: f64,
        face_indices: Vec<usize>,
        neighbor_indices: Vec<usize>,
        node_indices: Vec<usize>,
    ) -> Self {
        Self {
            index,
            center,
            volume,
            face_indices,
            neighbor_indices,
            node_indices,
        }
    }

    /// Returns the number of faces bounding this cell.
    pub fn num_faces(&self) -> usize {
        self.face_indices.len()
    }

    /// Returns the number of nodes defining this cell.
    pub fn num_nodes(&self) -> usize {
        self.node_indices.len()
    }

    /// Returns the number of neighbor cells.
    pub fn num_neighbors(&self) -> usize {
        self.neighbor_indices.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cell_new() {
        let cell = Cell::new(
            3,
            [1.0, 2.0, 0.0],
            0.5,
            vec![0, 1, 2, 3],
            vec![1, 2],
            vec![0, 1, 2, 3],
        );
        assert_eq!(cell.index, 3);
        assert_eq!(cell.volume, 0.5);
        assert_eq!(cell.num_faces(), 4);
        assert_eq!(cell.num_nodes(), 4);
        assert_eq!(cell.num_neighbors(), 2);
    }

    #[test]
    fn test_cell_counts() {
        let cell = Cell {
            index: 0,
            center: [0.0; 3],
            volume: 1.0,
            face_indices: vec![0, 1, 2],
            neighbor_indices: vec![1, 2, 3],
            node_indices: vec![0, 1, 2, 3, 4, 5],
        };
        assert_eq!(cell.num_faces(), 3);
        assert_eq!(cell.num_neighbors(), 3);
        assert_eq!(cell.num_nodes(), 6);
    }
}
