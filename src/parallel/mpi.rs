//! MPI-like parallel communication interface for distributed CFD simulations.
//!
//! Since we cannot depend on an actual MPI library, this module provides a
//! self-contained MPI-like interface that simulates distributed-memory
//! communication. In a real deployment, the halo exchange and global
//! reduction operations would be replaced by actual MPI calls.
//!
//! # Overview
//!
//! - [`MpiConfig`] — Rank and size information for the communicator.
//! - [`HaloExchanger`] — Halo exchange for distributed mesh fields.
//! - [`DistributedMesh`] — A local mesh partition with ghost/halo cells.
//!
//! # Author
//!
//! Shiyuan

use crate::discretization::{ScalarField, VectorField};
use crate::mesh::Mesh;
use crate::parallel::partition::Partition;

// ---------------------------------------------------------------------------
// MpiConfig
// ---------------------------------------------------------------------------

/// MPI rank information.
///
/// Stores the rank (process ID) and size (total number of processes)
/// for the MPI communicator. In serial mode, `rank = 0`, `size = 1`,
/// and `is_parallel = false`.
#[derive(Debug, Clone)]
pub struct MpiConfig {
    /// Rank of this process (0-based).
    pub rank: usize,
    /// Total number of processes in the communicator.
    pub size: usize,
    /// Whether the simulation is running in parallel.
    pub is_parallel: bool,
}

impl MpiConfig {
    /// Create a new MPI configuration for serial (single-process) mode.
    ///
    /// Defaults to `rank = 0`, `size = 1`, `is_parallel = false`.
    pub fn new() -> Self {
        Self {
            rank: 0,
            size: 1,
            is_parallel: false,
        }
    }

    /// Create an MPI configuration for parallel mode.
    ///
    /// # Arguments
    ///
    /// * `rank` — Rank of this process.
    /// * `size` — Total number of processes.
    pub fn parallel(rank: usize, size: usize) -> Self {
        Self {
            rank,
            size,
            is_parallel: size > 1,
        }
    }

    /// Returns `true` if this is the root process (rank 0).
    pub fn is_root(&self) -> bool {
        self.rank == 0
    }
}

impl Default for MpiConfig {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// HaloExchanger
// ---------------------------------------------------------------------------

/// Halo exchange manager for distributed mesh fields.
///
/// Manages the communication maps that describe which cell values must
/// be sent to and received from neighbouring processes during halo
/// exchanges.
///
/// In this self-contained implementation, the exchange operations are
/// no-ops (the data is already local). In a real MPI build, these
/// would invoke `MPI_Isend` / `MPI_Irecv` pairs.
///
/// # Author
///
/// Shiyuan
#[derive(Debug, Clone)]
pub struct HaloExchanger {
    /// MPI configuration for this process.
    pub config: MpiConfig,
    /// For each neighbour rank, the list of local cell indices to send.
    pub send_maps: Vec<Vec<usize>>,
    /// For each neighbour rank, the list of local cell indices to receive into.
    pub recv_maps: Vec<Vec<usize>>,
    /// Ranks of neighbouring processes.
    pub neighbor_ranks: Vec<usize>,
}

impl HaloExchanger {
    /// Create a new halo exchanger with the given MPI configuration.
    ///
    /// The communication maps are initially empty; call
    /// [`build_from_partitions`](Self::build_from_partitions) to populate them.
    pub fn new(config: MpiConfig) -> Self {
        Self {
            config,
            send_maps: Vec::new(),
            recv_maps: Vec::new(),
            neighbor_ranks: Vec::new(),
        }
    }

    /// Build communication maps from partition data.
    ///
    /// Determines which cells must be sent to and received from each
    /// neighbouring rank based on the ghost-cell lists in each partition.
    ///
    /// # Arguments
    ///
    /// * `partitions` — All mesh partitions (one per rank).
    /// * `my_rank`    — Rank of the local process.
    pub fn build_from_partitions(&mut self, partitions: &[Partition], my_rank: usize) {
        self.neighbor_ranks.clear();
        self.send_maps.clear();
        self.recv_maps.clear();

        if my_rank >= partitions.len() {
            return;
        }

        let my_partition = &partitions[my_rank];
        let owned: std::collections::HashSet<usize> =
            my_partition.cell_indices.iter().copied().collect();

        // For each other partition, check if it has ghost cells that we own.
        for (other_rank, partition) in partitions.iter().enumerate() {
            if other_rank == my_rank {
                continue;
            }

            // Cells that the other partition needs from us (we own them, they list as ghost).
            let mut send_cells = Vec::new();
            for &ghost_idx in &partition.ghost_cell_indices {
                if owned.contains(&ghost_idx) {
                    send_cells.push(ghost_idx);
                }
            }

            // Cells we need from the other partition (they own them, we list as ghost).
            let mut recv_cells = Vec::new();
            let other_owned: std::collections::HashSet<usize> =
                partition.cell_indices.iter().copied().collect();
            for &ghost_idx in &my_partition.ghost_cell_indices {
                if other_owned.contains(&ghost_idx) {
                    recv_cells.push(ghost_idx);
                }
            }

            if !send_cells.is_empty() || !recv_cells.is_empty() {
                self.neighbor_ranks.push(other_rank);
                self.send_maps.push(send_cells);
                self.recv_maps.push(recv_cells);
            }
        }
    }

    /// Exchange scalar field halo data with neighbouring processes.
    ///
    /// In this self-contained implementation, the field values are already
    /// available locally, so this is a no-op. In a real MPI build, this
    /// would perform non-blocking send/receive of halo data.
    ///
    /// # Arguments
    ///
    /// * `field` — The scalar field whose halo values should be exchanged.
    pub fn exchange_scalar_field(&self, _field: &mut ScalarField) {
        // No-op in serial / self-contained mode.
        // In a real MPI implementation:
        //   1. Pack send buffers from field.values using send_maps.
        //   2. MPI_Isend / MPI_Irecv with neighbour ranks.
        //   3. Unpack receive buffers into field.values using recv_maps.
    }

    /// Exchange vector field halo data with neighbouring processes.
    ///
    /// Delegates to [`exchange_scalar_field`](Self::exchange_scalar_field)
    /// for each component.
    ///
    /// # Arguments
    ///
    /// * `field` — The vector field whose halo values should be exchanged.
    pub fn exchange_vector_field(&self, field: &mut VectorField) {
        self.exchange_scalar_field(&mut field.x);
        self.exchange_scalar_field(&mut field.y);
        self.exchange_scalar_field(&mut field.z);
    }

    /// Global reduction: sum.
    ///
    /// In serial mode, returns the local value unchanged.
    ///
    /// # Arguments
    ///
    /// * `local_value` — The local contribution to sum.
    ///
    /// # Returns
    ///
    /// The global sum across all processes.
    pub fn global_sum(&self, local_value: f64) -> f64 {
        // In serial mode, the sum is just the local value.
        local_value
    }

    /// Global reduction: maximum.
    ///
    /// In serial mode, returns the local value unchanged.
    ///
    /// # Arguments
    ///
    /// * `local_value` — The local value to compare.
    ///
    /// # Returns
    ///
    /// The global maximum across all processes.
    pub fn global_max(&self, local_value: f64) -> f64 {
        local_value
    }

    /// Global reduction: minimum.
    ///
    /// In serial mode, returns the local value unchanged.
    ///
    /// # Arguments
    ///
    /// * `local_value` — The local value to compare.
    ///
    /// # Returns
    ///
    /// The global minimum across all processes.
    pub fn global_min(&self, local_value: f64) -> f64 {
        local_value
    }

    /// Barrier synchronization.
    ///
    /// In serial mode, this is a no-op. In a real MPI build, this would
    /// call `MPI_Barrier`.
    pub fn barrier(&self) {
        // No-op in serial mode.
    }
}

// ---------------------------------------------------------------------------
// DistributedMesh
// ---------------------------------------------------------------------------

/// A distributed mesh partition with ghost/halo cells.
///
/// Each process owns a [`local_mesh`] that contains its cells plus
/// ghost cells from neighbouring partitions. The
/// [`halo_exchanger`](Self::halo_exchanger) manages the communication
/// needed to keep halo values up to date.
///
/// # Author
///
/// Shiyuan
#[derive(Debug, Clone)]
pub struct DistributedMesh {
    /// The local mesh partition (owned cells + ghost cells).
    pub local_mesh: Mesh,
    /// Halo exchange manager.
    pub halo_exchanger: HaloExchanger,
    /// Offset of this partition's cells in the global cell numbering.
    pub global_cell_offset: usize,
    /// Total number of cells across all partitions.
    pub n_global_cells: usize,
}

impl DistributedMesh {
    /// Create a distributed mesh from a partition and the full mesh.
    ///
    /// Extracts the cells owned by the given partition (plus ghost cells)
    /// from the full mesh and builds the halo exchange maps.
    ///
    /// # Arguments
    ///
    /// * `mesh`        — The full (global) mesh.
    /// * `partitions`  — All mesh partitions.
    /// * `my_rank`     — Rank of the local process.
    ///
    /// # Returns
    ///
    /// A [`DistributedMesh`] containing the local mesh partition and
    /// communication maps.
    pub fn from_partition(mesh: &Mesh, partitions: &[Partition], my_rank: usize) -> Self {
        if my_rank >= partitions.len() {
            return Self {
                local_mesh: Mesh::new(mesh.dimension),
                halo_exchanger: HaloExchanger::new(MpiConfig::parallel(my_rank, partitions.len())),
                global_cell_offset: 0,
                n_global_cells: mesh.num_cells(),
            };
        }

        let _partition = &partitions[my_rank];
        let n_global_cells = mesh.num_cells();

        // Compute global cell offset.
        let global_cell_offset: usize = partitions
            .iter()
            .take(my_rank)
            .map(|p| p.cell_indices.len())
            .sum();

        // Build local mesh with owned cells.
        // For a full implementation, ghost cells would be appended with
        // renumbered indices. Here we copy the full mesh as a placeholder.
        let local_mesh = mesh.clone();

        let mut halo_exchanger = HaloExchanger::new(MpiConfig::parallel(my_rank, partitions.len()));
        halo_exchanger.build_from_partitions(partitions, my_rank);

        Self {
            local_mesh,
            halo_exchanger,
            global_cell_offset,
            n_global_cells,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{BoundaryPatch, BoundaryType, Cell, Face, Node};
    use crate::parallel::partition::partition_mesh;

    /// Build a simple 4-cell mesh for partitioning tests.
    fn make_quad_mesh() -> Mesh {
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

        let faces = vec![
            Face::new(0, 0, Some(1), [1.0, 0.0, 0.0], [1.0, 0.5, 0.0], vec![1, 4]),
            Face::new(1, 0, Some(2), [0.0, 1.0, 0.0], [0.5, 1.0, 0.0], vec![3, 4]),
            Face::new(2, 1, Some(3), [0.0, 1.0, 0.0], [1.5, 1.0, 0.0], vec![4, 5]),
            Face::new(3, 2, Some(3), [1.0, 0.0, 0.0], [1.0, 1.5, 0.0], vec![4, 7]),
            Face::new(4, 0, None, [-1.0, 0.0, 0.0], [0.0, 0.5, 0.0], vec![0, 3]),
            Face::new(5, 0, None, [0.0, -1.0, 0.0], [0.5, 0.0, 0.0], vec![0, 1]),
            Face::new(6, 1, None, [1.0, 0.0, 0.0], [2.0, 0.5, 0.0], vec![1, 2]),
            Face::new(7, 1, None, [0.0, -1.0, 0.0], [1.5, 0.0, 0.0], vec![1, 2]),
            Face::new(8, 2, None, [-1.0, 0.0, 0.0], [0.0, 1.5, 0.0], vec![3, 6]),
            Face::new(9, 2, None, [0.0, 1.0, 0.0], [0.5, 2.0, 0.0], vec![6, 7]),
            Face::new(10, 3, None, [1.0, 0.0, 0.0], [2.0, 1.5, 0.0], vec![5, 8]),
            Face::new(11, 3, None, [0.0, 1.0, 0.0], [1.5, 2.0, 0.0], vec![7, 8]),
        ];

        let cell_face_indices: [Vec<usize>; 4] = [
            vec![0, 1, 4, 5],
            vec![0, 2, 6, 7],
            vec![1, 3, 8, 9],
            vec![2, 3, 10, 11],
        ];
        let cell_neighbor_indices: [Vec<usize>; 4] = [
            vec![1, 2],
            vec![0, 3],
            vec![0, 3],
            vec![1, 2],
        ];
        let centers = [[0.5, 0.5, 0.0], [1.5, 0.5, 0.0], [0.5, 1.5, 0.0], [1.5, 1.5, 0.0]];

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

        Mesh {
            nodes,
            faces,
            cells,
            boundary_patches: vec![
                BoundaryPatch::new("bottom".to_string(), vec![5, 7], BoundaryType::Wall),
                BoundaryPatch::new("top".to_string(), vec![9, 11], BoundaryType::Wall),
                BoundaryPatch::new("left".to_string(), vec![4, 8], BoundaryType::Wall),
                BoundaryPatch::new("right".to_string(), vec![6, 10], BoundaryType::Wall),
            ],
            dimension: 3,
        }
    }

    #[test]
    fn test_mpi_config_new() {
        let config = MpiConfig::new();
        assert_eq!(config.rank, 0);
        assert_eq!(config.size, 1);
        assert!(!config.is_parallel);
        assert!(config.is_root());
    }

    #[test]
    fn test_mpi_config_parallel() {
        let config = MpiConfig::parallel(2, 4);
        assert_eq!(config.rank, 2);
        assert_eq!(config.size, 4);
        assert!(config.is_parallel);
        assert!(!config.is_root());
    }

    #[test]
    fn test_mpi_config_root() {
        let config = MpiConfig::parallel(0, 4);
        assert!(config.is_root());
    }

    #[test]
    fn test_halo_exchanger_new() {
        let config = MpiConfig::new();
        let exchanger = HaloExchanger::new(config);
        assert!(exchanger.send_maps.is_empty());
        assert!(exchanger.recv_maps.is_empty());
        assert!(exchanger.neighbor_ranks.is_empty());
    }

    #[test]
    fn test_halo_exchanger_build_from_partitions() {
        let mesh = make_quad_mesh();
        let partitions = partition_mesh(&mesh, 2);
        assert_eq!(partitions.len(), 2);

        let config = MpiConfig::parallel(0, 2);
        let mut exchanger = HaloExchanger::new(config);
        exchanger.build_from_partitions(&partitions, 0);

        // In a connected mesh with 2 partitions, rank 0 should have neighbours.
        assert!(!exchanger.neighbor_ranks.is_empty());
    }

    #[test]
    fn test_halo_exchanger_global_reductions() {
        let config = MpiConfig::new();
        let exchanger = HaloExchanger::new(config);

        assert!((exchanger.global_sum(5.0) - 5.0).abs() < 1e-15);
        assert!((exchanger.global_max(3.0) - 3.0).abs() < 1e-15);
        assert!((exchanger.global_min(7.0) - 7.0).abs() < 1e-15);
    }

    #[test]
    fn test_halo_exchanger_barrier() {
        let config = MpiConfig::new();
        let exchanger = HaloExchanger::new(config);
        // Should not panic.
        exchanger.barrier();
    }

    #[test]
    fn test_exchange_scalar_field() {
        let config = MpiConfig::new();
        let exchanger = HaloExchanger::new(config);
        let mut field = ScalarField::constant("T", 10, 4, 300.0);
        // Should not panic.
        exchanger.exchange_scalar_field(&mut field);
        // Values should be unchanged in serial mode.
        assert!(field.values.iter().all(|&v| (v - 300.0).abs() < 1e-10));
    }

    #[test]
    fn test_exchange_vector_field() {
        let config = MpiConfig::new();
        let exchanger = HaloExchanger::new(config);
        let mut field = VectorField::constant("U", 10, 4, 1.0, 0.0, 0.0);
        // Should not panic.
        exchanger.exchange_vector_field(&mut field);
    }

    #[test]
    fn test_distributed_mesh_from_partition() {
        let mesh = make_quad_mesh();
        let partitions = partition_mesh(&mesh, 2);

        let dist_mesh = DistributedMesh::from_partition(&mesh, &partitions, 0);
        assert_eq!(dist_mesh.n_global_cells, 4);
        assert!(dist_mesh.global_cell_offset < 4);
    }

    #[test]
    fn test_distributed_mesh_invalid_rank() {
        let mesh = make_quad_mesh();
        let partitions = partition_mesh(&mesh, 2);

        let dist_mesh = DistributedMesh::from_partition(&mesh, &partitions, 99);
        assert_eq!(dist_mesh.n_global_cells, 4);
        assert_eq!(dist_mesh.local_mesh.num_cells(), 0);
    }
}
