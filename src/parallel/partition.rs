//! Mesh partitioning for domain decomposition.
//!
//! Implements a simple BFS-based greedy graph partitioning algorithm
//! that divides the mesh into roughly equal-sized partitions while
//! minimizing the number of cut edges (partition boundary faces).
//!
//! # Algorithm
//!
//! The algorithm proceeds as follows:
//!
//! 1. Build a cell-to-cell adjacency graph from the mesh face connectivity.
//! 2. For each partition, perform a breadth-first search starting from an
//!    unassigned seed cell, assigning cells until the target partition size
//!    is reached.
//! 3. After all cells are assigned, identify ghost cells (cells owned by
//!    other partitions but adjacent to cells in this partition) and
//!    partition boundary faces.
//!
//! # Author
//!
//! Shiyuan

use crate::mesh::Mesh;
use std::collections::{HashSet, VecDeque};

/// A partition of the mesh containing owned cells, ghost cells, and boundary faces.
///
/// Each partition owns a subset of the mesh cells. Ghost cells are cells
/// owned by other partitions that are needed for stencil computations.
/// Boundary faces are faces that lie on the interface between two partitions.
#[derive(Debug, Clone)]
pub struct Partition {
    /// Unique identifier for this partition.
    pub id: usize,
    /// Indices of cells owned by this partition.
    pub cell_indices: Vec<usize>,
    /// Indices of cells owned by other partitions but needed as ghost cells.
    pub ghost_cell_indices: Vec<usize>,
    /// Indices of faces on partition boundaries (faces whose owner and neighbor
    /// belong to different partitions).
    pub boundary_face_indices: Vec<usize>,
}

/// Partitions a mesh into the specified number of partitions using a BFS-based
/// greedy algorithm.
///
/// The algorithm attempts to create partitions of roughly equal size while
/// keeping partition boundaries as small as possible (minimizing communication).
///
/// # Arguments
///
/// * `mesh` - The computational mesh to partition.
/// * `num_partitions` - The desired number of partitions.
///
/// # Returns
///
/// A vector of [`Partition`] structs, one per partition. If `num_partitions` is 0,
/// returns an empty vector. If `num_partitions` exceeds the number of cells,
/// partitions with no cells are still created.
///
/// # Examples
///
/// ```
/// use syfluid::mesh::Mesh;
/// use syfluid::parallel::partition::partition_mesh;
///
/// let mesh = Mesh::new(3);
/// let partitions = partition_mesh(&mesh, 4);
/// assert_eq!(partitions.len(), 0); // empty mesh -> empty result
/// ```
pub fn partition_mesh(mesh: &Mesh, num_partitions: usize) -> Vec<Partition> {
    if num_partitions == 0 || mesh.num_cells() == 0 {
        return Vec::new();
    }

    let num_cells = mesh.num_cells();
    let adjacency = mesh.cell_adjacency();
    let target_size = (num_cells + num_partitions - 1) / num_partitions;

    // Assign each cell to a partition
    let mut assignment = vec![usize::MAX; num_cells];
    let mut partitions = Vec::with_capacity(num_partitions);

    for part_id in 0..num_partitions {
        let mut cell_indices = Vec::with_capacity(target_size);

        // Find a seed cell: first unassigned cell
        let seed = assignment.iter().position(|&p| p == usize::MAX);

        if let Some(seed) = seed {
            // BFS from the seed cell
            let mut queue = VecDeque::new();
            queue.push_back(seed);
            assignment[seed] = part_id;

            while let Some(cell_idx) = queue.pop_front() {
                cell_indices.push(cell_idx);

                if cell_indices.len() >= target_size {
                    break;
                }

                // Visit neighbors
                for &neighbor in &adjacency[cell_idx] {
                    if assignment[neighbor] == usize::MAX {
                        assignment[neighbor] = part_id;
                        queue.push_back(neighbor);
                    }
                }
            }

            // Drain remaining queued cells that were already assigned to this
            // partition but not yet added to cell_indices. Revert assignments
            // for cells beyond the target size.
            while let Some(cell_idx) = queue.pop_front() {
                if cell_indices.len() >= target_size {
                    if assignment[cell_idx] == part_id {
                        assignment[cell_idx] = usize::MAX;
                    }
                    continue;
                }
                cell_indices.push(cell_idx);
            }
        }

        partitions.push(Partition {
            id: part_id,
            cell_indices,
            ghost_cell_indices: Vec::new(),
            boundary_face_indices: Vec::new(),
        });
    }

    // Assign any remaining unassigned cells to the last partition
    for cell_idx in 0..num_cells {
        if assignment[cell_idx] == usize::MAX {
            let last = num_partitions - 1;
            partitions[last].cell_indices.push(cell_idx);
            assignment[cell_idx] = last;
        }
    }

    // Identify ghost cells and boundary faces for each partition
    for part_id in 0..num_partitions {
        let owned: HashSet<usize> = partitions[part_id].cell_indices.iter().copied().collect();
        let mut ghost_set = HashSet::new();
        let mut boundary_faces = Vec::new();

        for &cell_idx in &partitions[part_id].cell_indices {
            for &face_idx in &mesh.cells[cell_idx].face_indices {
                let face = &mesh.faces[face_idx];

                if face.is_internal() {
                    let other = if face.owner == cell_idx {
                        face.neighbor.expect("internal face must have neighbor")
                    } else {
                        face.owner
                    };

                    if !owned.contains(&other) {
                        // This face is on a partition boundary
                        boundary_faces.push(face_idx);
                        // The other cell is a ghost cell
                        ghost_set.insert(other);
                    }
                }
            }
        }

        partitions[part_id].ghost_cell_indices = ghost_set.into_iter().collect();
        partitions[part_id].boundary_face_indices = boundary_faces;
    }

    partitions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{BoundaryPatch, BoundaryType, Cell, Face, Mesh, Node};

    /// Builds a simple 1D mesh of `n` cells arranged in a line.
    fn build_line_mesh(n: usize) -> Mesh {
        let mut cells = Vec::with_capacity(n);
        let mut faces = Vec::with_capacity(n + 1);
        let mut nodes = Vec::new();

        for i in 0..=n {
            nodes.push(Node::new(i, [i as f64, 0.0, 0.0]));
        }

        for i in 0..n {
            let center = [i as f64 + 0.5, 0.0, 0.0];
            let mut cell_faces = Vec::new();

            // Left face
            if i == 0 {
                let face_idx = faces.len();
                faces.push(Face::new(
                    face_idx,
                    i,
                    None,
                    [-1.0, 0.0, 0.0],
                    [i as f64, 0.0, 0.0],
                    vec![i],
                ));
                cell_faces.push(face_idx);
            } else {
                // Internal face shared with previous cell (already created)
                cell_faces.push(i - 1 + i); // face index for internal face between i-1 and i
            }

            // Right face (internal or boundary)
            if i < n - 1 {
                let face_idx = faces.len();
                faces.push(Face::new(
                    face_idx,
                    i,
                    Some(i + 1),
                    [1.0, 0.0, 0.0],
                    [(i + 1) as f64, 0.0, 0.0],
                    vec![i + 1],
                ));
                cell_faces.push(face_idx);
            } else {
                let face_idx = faces.len();
                faces.push(Face::new(
                    face_idx,
                    i,
                    None,
                    [1.0, 0.0, 0.0],
                    [(i + 1) as f64, 0.0, 0.0],
                    vec![i + 1],
                ));
                cell_faces.push(face_idx);
            }

            cells.push(Cell::new(
                i,
                center,
                1.0,
                cell_faces,
                if i > 0 { vec![i - 1] } else { vec![] },
                if i < n - 1 { vec![i + 1] } else { vec![] },
            ));
        }

        // Fix face indices for cells: rebuild properly
        // Clear and rebuild faces and cells with correct indices
        faces.clear();
        cells.clear();

        // Create faces first
        for i in 0..=n {
            if i == 0 {
                faces.push(Face::new(i, 0, None, [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], vec![0]));
            } else if i == n {
                faces.push(Face::new(i, n - 1, None, [1.0, 0.0, 0.0], [n as f64, 0.0, 0.0], vec![n]));
            } else {
                faces.push(Face::new(i, i - 1, Some(i), [1.0, 0.0, 0.0], [i as f64, 0.0, 0.0], vec![i]));
            }
        }

        // Create cells referencing faces
        for i in 0..n {
            let center = [i as f64 + 0.5, 0.0, 0.0];
            let left_face = i;       // face at x=i
            let right_face = i + 1;  // face at x=i+1
            let mut neighbor_indices = Vec::new();
            if i > 0 { neighbor_indices.push(i - 1); }
            if i < n - 1 { neighbor_indices.push(i + 1); }

            cells.push(Cell::new(
                i,
                center,
                1.0,
                vec![left_face, right_face],
                neighbor_indices,
                vec![i, i + 1],
            ));
        }

        let left_patch = BoundaryPatch::new("left".to_string(), vec![0], BoundaryType::Wall);
        let right_patch = BoundaryPatch::new("right".to_string(), vec![n], BoundaryType::Wall);

        Mesh {
            nodes,
            faces,
            cells,
            boundary_patches: vec![left_patch, right_patch],
            dimension: 3,
        }
    }

    /// Builds a simple 2×2 quad mesh (4 cells).
    fn build_quad_mesh() -> Mesh {
        let nodes = vec![
            Node::new(0, [0.0, 0.0, 0.0]),
            Node::new(1, [1.0, 0.0, 0.0]),
            Node::new(2, [2.0, 0.0, 0.0]),
            Node::new(3, [0.0, 1.0, 0.0]),
            Node::new(4, [1.0, 1.0, 0.0]),
            Node::new(5, [2.0, 1.0, 0.0]),
            Node::new(6, [0.0, 2.0, 0.0]),
            Node::new(7, [1.0, 2.0, 0.0]),
            Node::new(8, [2.0, 2.0, 0.0]),
        ];

        // Cell layout:
        // [0][1]
        // [2][3]
        // Cell centers
        let centers = [[0.5, 0.5, 0.0], [1.5, 0.5, 0.0], [0.5, 1.5, 0.0], [1.5, 1.5, 0.0]];

        // Internal faces
        let mut faces = vec![
            Face::new(0, 0, Some(1), [1.0, 0.0, 0.0], [1.0, 0.5, 0.0], vec![1, 4]),   // between 0 and 1
            Face::new(1, 0, Some(2), [0.0, 1.0, 0.0], [0.5, 1.0, 0.0], vec![3, 4]),   // between 0 and 2
            Face::new(2, 1, Some(3), [0.0, 1.0, 0.0], [1.5, 1.0, 0.0], vec![4, 5]),   // between 1 and 3
            Face::new(3, 2, Some(3), [1.0, 0.0, 0.0], [1.0, 1.5, 0.0], vec![4, 7]),   // between 2 and 3
        ];

        // Boundary faces
        faces.push(Face::new(4, 0, None, [-1.0, 0.0, 0.0], [0.0, 0.5, 0.0], vec![0, 3]));   // left of 0
        faces.push(Face::new(5, 0, None, [0.0, -1.0, 0.0], [0.5, 0.0, 0.0], vec![0, 1]));   // bottom of 0
        faces.push(Face::new(6, 1, None, [1.0, 0.0, 0.0], [2.0, 0.5, 0.0], vec![1, 2]));    // right of 1
        faces.push(Face::new(7, 1, None, [0.0, -1.0, 0.0], [1.5, 0.0, 0.0], vec![1, 2]));   // bottom of 1
        faces.push(Face::new(8, 2, None, [-1.0, 0.0, 0.0], [0.0, 1.5, 0.0], vec![3, 6]));   // left of 2
        faces.push(Face::new(9, 2, None, [0.0, 1.0, 0.0], [0.5, 2.0, 0.0], vec![6, 7]));    // top of 2
        faces.push(Face::new(10, 3, None, [1.0, 0.0, 0.0], [2.0, 1.5, 0.0], vec![5, 8]));   // right of 3
        faces.push(Face::new(11, 3, None, [0.0, 1.0, 0.0], [1.5, 2.0, 0.0], vec![7, 8]));   // top of 3

        // Cell face indices
        let cell_face_indices: [Vec<usize>; 4] = [
            vec![0, 1, 4, 5],    // 0: internal(0,1), boundary(4,5)
            vec![0, 2, 6, 7],    // 1: internal(0,2), boundary(6,7)
            vec![1, 3, 8, 9],    // 2: internal(1,3), boundary(8,9)
            vec![2, 3, 10, 11],  // 3: internal(2,3), boundary(10,11)
        ];

        let cell_neighbor_indices: [Vec<usize>; 4] = [
            vec![1, 2],  // 0
            vec![0, 3],  // 1
            vec![0, 3],  // 2
            vec![1, 2],  // 3
        ];

        let cells: Vec<Cell> = (0..4)
            .map(|i| {
                Cell::new(
                    i,
                    centers[i],
                    1.0,
                    cell_face_indices[i].clone(),
                    cell_neighbor_indices[i].clone(),
                    vec![],
                )
            })
            .collect();

        let bottom = BoundaryPatch::new("bottom".to_string(), vec![5, 7], BoundaryType::Wall);
        let top = BoundaryPatch::new("top".to_string(), vec![9, 11], BoundaryType::Wall);
        let left = BoundaryPatch::new("left".to_string(), vec![4, 8], BoundaryType::Wall);
        let right = BoundaryPatch::new("right".to_string(), vec![6, 10], BoundaryType::Wall);

        Mesh {
            nodes,
            faces,
            cells,
            boundary_patches: vec![bottom, top, left, right],
            dimension: 3,
        }
    }

    #[test]
    fn test_empty_mesh() {
        let mesh = Mesh::new(3);
        let partitions = partition_mesh(&mesh, 4);
        assert!(partitions.is_empty());
    }

    #[test]
    fn test_zero_partitions() {
        let mesh = build_line_mesh(10);
        let partitions = partition_mesh(&mesh, 0);
        assert!(partitions.is_empty());
    }

    #[test]
    fn test_single_partition() {
        let mesh = build_line_mesh(10);
        let partitions = partition_mesh(&mesh, 1);
        assert_eq!(partitions.len(), 1);
        assert_eq!(partitions[0].cell_indices.len(), 10);
        assert!(partitions[0].ghost_cell_indices.is_empty());
        assert!(partitions[0].boundary_face_indices.is_empty());
    }

    #[test]
    fn test_all_cells_assigned() {
        let mesh = build_line_mesh(10);
        let num_parts = 3;
        let partitions = partition_mesh(&mesh, num_parts);

        let total_cells: usize = partitions.iter().map(|p| p.cell_indices.len()).sum();
        assert_eq!(total_cells, 10);
        assert_eq!(partitions.len(), num_parts);

        // No cell should appear in two partitions
        let mut all_cells: Vec<usize> = partitions
            .iter()
            .flat_map(|p| p.cell_indices.iter().copied())
            .collect();
        all_cells.sort();
        all_cells.dedup();
        assert_eq!(all_cells.len(), 10);
    }

    #[test]
    fn test_partition_ids() {
        let mesh = build_line_mesh(8);
        let partitions = partition_mesh(&mesh, 4);
        for (i, p) in partitions.iter().enumerate() {
            assert_eq!(p.id, i);
        }
    }

    #[test]
    fn test_ghost_cells_detected() {
        let mesh = build_quad_mesh();
        let partitions = partition_mesh(&mesh, 2);

        // With 4 cells and 2 partitions, each partition should have 2 cells.
        assert_eq!(partitions.len(), 2);

        let total_cells: usize = partitions.iter().map(|p| p.cell_indices.len()).sum();
        assert_eq!(total_cells, 4);

        // At least one partition should have ghost cells since the mesh is connected
        let has_ghosts = partitions.iter().any(|p| !p.ghost_cell_indices.is_empty());
        assert!(
            has_ghosts,
            "At least one partition should have ghost cells in a connected mesh"
        );
    }

    #[test]
    fn test_boundary_faces_detected() {
        let mesh = build_quad_mesh();
        let partitions = partition_mesh(&mesh, 2);

        // In a connected mesh with 2 partitions, there should be boundary faces
        let has_boundary = partitions
            .iter()
            .any(|p| !p.boundary_face_indices.is_empty());
        assert!(
            has_boundary,
            "At least one partition should have boundary faces in a connected mesh"
        );
    }

    #[test]
    fn test_more_partitions_than_cells() {
        let mesh = build_line_mesh(2);
        let partitions = partition_mesh(&mesh, 5);
        assert_eq!(partitions.len(), 5);

        let total_cells: usize = partitions.iter().map(|p| p.cell_indices.len()).sum();
        assert_eq!(total_cells, 2);
    }
}
