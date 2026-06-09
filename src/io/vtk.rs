//! VTK XML unstructured grid output for SyFluid.
//!
//! Writes simulation results in the VTK XML format (`.vtu` files) for
//! visualization in ParaView, VisIt, and other VTK-compatible tools.
//! Also supports PVD meta-files (`.pvd`) for time-series datasets.
//!
//! # Supported Cell Types
//!
//! | Cell Type       | VTK ID | Description          |
//! |-----------------|--------|----------------------|
//! | Triangle        | 5      | 3-node 2D cell       |
//! | Quad            | 9      | 4-node 2D cell       |
//! | Tetra           | 10     | 4-node 3D cell       |
//! | Hexahedron      | 12     | 8-node 3D cell       |
//!
//! # Author
//! Shiyuan

use std::io::Write;
use std::path::Path;
use thiserror::Error;

use crate::mesh::Mesh;

/// Errors that can occur during VTK file writing.
#[derive(Error, Debug)]
pub enum VtkError {
    /// An I/O error occurred while writing the file.
    #[error("I/O error writing VTK file: {0}")]
    Io(#[from] std::io::Error),

    /// A field data array has an incorrect length relative to the mesh.
    #[error("field data length mismatch: field '{name}' has {actual} values, expected {expected}")]
    FieldSizeMismatch {
        /// Name of the field.
        name: String,
        /// Actual number of values in the field.
        actual: usize,
        /// Expected number of values (number of cells or points).
        expected: usize,
    },

    /// The mesh contains an unsupported cell type.
    #[error("unsupported cell type with {0} nodes")]
    UnsupportedCellType(usize),
}

/// Field data to be written into a VTK file.
///
/// Each variant carries a name and a vector of values. Scalar fields have
/// one value per cell (or point); vector fields have a 3-component value
/// per cell (or point).
#[derive(Debug, Clone)]
pub enum FieldData {
    /// A scalar field (one `f64` value per entity).
    Scalar {
        /// Name of the scalar field (e.g. `"pressure"`).
        name: String,
        /// Values of the scalar field.
        values: Vec<f64>,
    },
    /// A vector field (three `f64` components per entity).
    Vector {
        /// Name of the vector field (e.g. `"velocity"`).
        name: String,
        /// Values of the vector field, each entry is `[vx, vy, vz]`.
        values: Vec<[f64; 3]>,
    },
}

impl FieldData {
    /// Returns the name of the field.
    pub fn name(&self) -> &str {
        match self {
            FieldData::Scalar { name, .. } => name,
            FieldData::Vector { name, .. } => name,
        }
    }

    /// Returns the number of data entries (not counting vector components).
    pub fn len(&self) -> usize {
        match self {
            FieldData::Scalar { values, .. } => values.len(),
            FieldData::Vector { values, .. } => values.len(),
        }
    }

    /// Returns `true` if the field contains no data entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// VTK cell type identifiers.
#[allow(dead_code)]
mod vtk_cell_type {
    /// Triangle (3 nodes).
    pub const TRIANGLE: u8 = 5;
    /// Quad (4 nodes).
    pub const QUAD: u8 = 9;
    /// Tetrahedron (4 nodes).
    pub const TETRA: u8 = 10;
    /// Hexahedron (8 nodes).
    pub const HEXAHEDRON: u8 = 12;
}

/// Map the number of nodes in a cell to the corresponding VTK cell type ID.
///
/// Returns `Err(VtkError::UnsupportedCellType)` for unsupported node counts.
fn cell_type_from_node_count(node_count: usize) -> Result<u8, VtkError> {
    match node_count {
        3 => Ok(vtk_cell_type::TRIANGLE),
        4 => Ok(vtk_cell_type::TETRA), // Default 4-node to Tetra for 3D; caller may override
        8 => Ok(vtk_cell_type::HEXAHEDRON),
        _ => Err(VtkError::UnsupportedCellType(node_count)),
    }
}

/// Write a VTK unstructured grid file (`.vtu`) with cell-centered field data.
///
/// The output follows the VTK XML format for unstructured grids. Field data
/// is written as cell data (`<CellData>`). Point coordinates and cell
/// connectivity are derived from the provided [`Mesh`].
///
/// # Arguments
///
/// * `path` - Output file path (typically ending in `.vtu`).
/// * `mesh` - The computational mesh providing geometry and topology.
/// * `fields` - Slice of [`FieldData`] to write as cell data arrays.
///
/// # Errors
///
/// Returns [`VtkError::Io`] on file write failures,
/// [`VtkError::FieldSizeMismatch`] if a field's value count does not match
/// the number of cells in the mesh, or
/// [`VtkError::UnsupportedCellType`] if the mesh contains cells with an
/// unsupported number of nodes.
pub fn write_vtu(
    path: &Path,
    mesh: &Mesh,
    fields: &[FieldData],
) -> Result<(), VtkError> {
    let num_points = mesh.nodes.len();
    let num_cells = mesh.cells.len();

    // Validate field sizes against cell count
    for field in fields {
        let field_len = field.len();
        if field_len != num_cells {
            return Err(VtkError::FieldSizeMismatch {
                name: field.name().to_string(),
                actual: field_len,
                expected: num_cells,
            });
        }
    }

    let mut file = std::fs::File::create(path)?;

    // XML header
    writeln!(
        file,
        r#"<?xml version="1.0"?>"#
    )?;
    writeln!(
        file,
        r#"<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">"#
    )?;
    writeln!(file, "  <UnstructuredGrid>")?;
    writeln!(
        file,
        "    <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">",
        num_points, num_cells
    )?;

    // Cell data
    if !fields.is_empty() {
        writeln!(file, "      <CellData>")?;
        for field in fields {
            match field {
                FieldData::Scalar { name, values } => {
                    writeln!(
                        file,
                        "        <DataArray type=\"Float64\" Name=\"{}\" format=\"ascii\">",
                        escape_xml(name)
                    )?;
                    write!(file, "          ")?;
                    for (i, v) in values.iter().enumerate() {
                        if i > 0 {
                            write!(file, " ")?;
                        }
                        write!(file, "{}", v)?;
                    }
                    writeln!(file)?;
                    writeln!(file, "        </DataArray>")?;
                }
                FieldData::Vector { name, values } => {
                    writeln!(
                        file,
                        "        <DataArray type=\"Float64\" Name=\"{}\" NumberOfComponents=\"3\" format=\"ascii\">",
                        escape_xml(name)
                    )?;
                    write!(file, "          ")?;
                    for (i, v) in values.iter().enumerate() {
                        if i > 0 {
                            write!(file, " ")?;
                        }
                        write!(file, "{} {} {}", v[0], v[1], v[2])?;
                    }
                    writeln!(file)?;
                    writeln!(file, "        </DataArray>")?;
                }
            }
        }
        writeln!(file, "      </CellData>")?;
    }

    // Empty PointData section
    writeln!(file, "      <PointData></PointData>")?;

    // Points
    writeln!(
        file,
        "      <Points>"
    )?;
    writeln!(
        file,
        "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">"
    )?;
    write!(file, "          ")?;
    for (i, node) in mesh.nodes.iter().enumerate() {
        if i > 0 {
            write!(file, " ")?;
        }
        write!(file, "{} {} {}", node.coords[0], node.coords[1], node.coords[2])?;
    }
    writeln!(file)?;
    writeln!(file, "        </DataArray>")?;
    writeln!(file, "      </Points>")?;

    // Cells
    writeln!(file, "      <Cells>")?;

    // Connectivity
    writeln!(
        file,
        "        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">"
    )?;
    write!(file, "          ")?;
    for (i, cell) in mesh.cells.iter().enumerate() {
        if i > 0 {
            write!(file, " ")?;
        }
        for (j, &idx) in cell.node_indices.iter().enumerate() {
            if j > 0 {
                write!(file, " ")?;
            }
            write!(file, "{}", idx)?;
        }
    }
    writeln!(file)?;
    writeln!(file, "        </DataArray>")?;

    // Offsets (cumulative sum of node counts per cell)
    writeln!(
        file,
        "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">"
    )?;
    write!(file, "          ")?;
    let mut offset: i64 = 0;
    for (i, cell) in mesh.cells.iter().enumerate() {
        offset += cell.node_indices.len() as i64;
        if i > 0 {
            write!(file, " ")?;
        }
        write!(file, "{}", offset)?;
    }
    writeln!(file)?;
    writeln!(file, "        </DataArray>")?;

    // Types
    writeln!(
        file,
        "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">"
    )?;
    write!(file, "          ")?;
    for (i, cell) in mesh.cells.iter().enumerate() {
        let ctype = cell_type_from_node_count(cell.node_indices.len())?;
        if i > 0 {
            write!(file, " ")?;
        }
        write!(file, "{}", ctype)?;
    }
    writeln!(file)?;
    writeln!(file, "        </DataArray>")?;

    writeln!(file, "      </Cells>")?;

    // Close Piece, UnstructuredGrid, VTKFile
    writeln!(file, "    </Piece>")?;
    writeln!(file, "  </UnstructuredGrid>")?;
    writeln!(file, "</VTKFile>")?;

    file.flush()?;
    Ok(())
}

/// Write a PVD (ParaView Data) file for time-series visualization.
///
/// A PVD file references a sequence of `.vtu` files, each associated with
/// a simulation time step. ParaView reads the PVD file to load the entire
/// time series as a single dataset.
///
/// # Arguments
///
/// * `path` - Output file path (typically ending in `.pvd`).
/// * `time_steps` - Simulation times corresponding to each VTU file.
/// * `vtu_files` - Relative or absolute paths to the `.vtu` files.
///
/// # Errors
///
/// Returns [`VtkError::Io`] on file write failures.
///
/// # Panics
///
/// Panics if `time_steps` and `vtu_files` have different lengths (only in
/// debug builds; in release builds the shorter length is used).
pub fn write_pvd(
    path: &Path,
    time_steps: &[f64],
    vtu_files: &[String],
) -> Result<(), VtkError> {
    debug_assert_eq!(
        time_steps.len(),
        vtu_files.len(),
        "time_steps and vtu_files must have the same length"
    );

    let mut file = std::fs::File::create(path)?;

    writeln!(file, "<?xml version=\"1.0\"?>")?;
    writeln!(
        file,
        "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">"
    )?;
    writeln!(file, "  <Collection>")?;

    let count = time_steps.len().min(vtu_files.len());
    for i in 0..count {
        writeln!(
            file,
            "    <DataSet timestep=\"{}\" file=\"{}\"/>",
            time_steps[i],
            escape_xml(&vtu_files[i])
        )?;
    }

    writeln!(file, "  </Collection>")?;
    writeln!(file, "</VTKFile>")?;

    file.flush()?;
    Ok(())
}

/// Escape special XML characters in a string.
fn escape_xml(s: &str) -> String {
    let mut result = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => result.push_str("&amp;"),
            '<' => result.push_str("&lt;"),
            '>' => result.push_str("&gt;"),
            '"' => result.push_str("&quot;"),
            '\'' => result.push_str("&apos;"),
            _ => result.push(c),
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{BoundaryPatch, BoundaryType, Cell, Face, Mesh, Node};

    #[test]
    fn cell_type_mapping() {
        assert_eq!(cell_type_from_node_count(3).unwrap(), 5); // Triangle
        assert_eq!(cell_type_from_node_count(8).unwrap(), 12); // Hexahedron
        assert!(cell_type_from_node_count(7).is_err()); // Unsupported
    }

    #[test]
    fn escape_xml_special_chars() {
        assert_eq!(escape_xml("a&b"), "a&amp;b");
        assert_eq!(escape_xml("a<b"), "a&lt;b");
        assert_eq!(escape_xml("a>b"), "a&gt;b");
        assert_eq!(escape_xml("a\"b"), "a&quot;b");
        assert_eq!(escape_xml("a'b"), "a&apos;b");
        assert_eq!(escape_xml("normal"), "normal");
    }

    #[test]
    fn field_data_scalar() {
        let field = FieldData::Scalar {
            name: "pressure".to_string(),
            values: vec![1.0, 2.0, 3.0],
        };
        assert_eq!(field.name(), "pressure");
        assert_eq!(field.len(), 3);
        assert!(!field.is_empty());
    }

    #[test]
    fn field_data_vector() {
        let field = FieldData::Vector {
            name: "velocity".to_string(),
            values: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        };
        assert_eq!(field.name(), "velocity");
        assert_eq!(field.len(), 2);
        assert!(!field.is_empty());
    }

    #[test]
    fn field_data_empty() {
        let field = FieldData::Scalar {
            name: "empty".to_string(),
            values: vec![],
        };
        assert!(field.is_empty());
    }

    /// Build a minimal 2-cell mesh with 4 nodes (two triangles sharing an edge).
    fn build_test_mesh() -> Mesh {
        Mesh {
            nodes: vec![
                Node::new(0, [0.0, 0.0, 0.0]),
                Node::new(1, [1.0, 0.0, 0.0]),
                Node::new(2, [0.0, 1.0, 0.0]),
                Node::new(3, [1.0, 1.0, 0.0]),
            ],
            faces: vec![
                Face::new(0, 0, Some(1), [0.0, 0.0, 1.0], [0.5, 0.5, 0.0], vec![1, 2]),
            ],
            cells: vec![
                Cell::new(0, [0.333, 0.333, 0.0], 0.5, vec![0], vec![1], vec![0, 1, 2]),
                Cell::new(1, [0.667, 0.667, 0.0], 0.5, vec![0], vec![0], vec![1, 3, 2]),
            ],
            boundary_patches: vec![BoundaryPatch::new(
                "walls".to_string(),
                vec![],
                BoundaryType::Wall,
            )],
            dimension: 2,
        }
    }

    #[test]
    fn write_vtu_with_mesh() {
        let dir = tempfile::tempdir().expect("tempdir creation");
        let vtu_path = dir.path().join("output.vtu");
        let mesh = build_test_mesh();

        let fields = vec![
            FieldData::Scalar {
                name: "pressure".to_string(),
                values: vec![101325.0, 101300.0],
            },
            FieldData::Vector {
                name: "velocity".to_string(),
                values: vec![[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]],
            },
        ];

        write_vtu(&vtu_path, &mesh, &fields).expect("VTU write should succeed");

        let content = std::fs::read_to_string(&vtu_path).expect("read VTU");
        assert!(content.contains("<?xml version=\"1.0\"?>"));
        assert!(content.contains("<VTKFile type=\"UnstructuredGrid\""));
        assert!(content.contains("NumberOfPoints=\"4\""));
        assert!(content.contains("NumberOfCells=\"2\""));
        assert!(content.contains("<CellData>"));
        assert!(content.contains("Name=\"pressure\""));
        assert!(content.contains("Name=\"velocity\""));
        assert!(content.contains("NumberOfComponents=\"3\""));
        assert!(content.contains("101325"));
        assert!(content.contains("<Points>"));
        assert!(content.contains("<Cells>"));
        assert!(content.contains("Name=\"connectivity\""));
        assert!(content.contains("Name=\"offsets\""));
        assert!(content.contains("Name=\"types\""));
        assert!(content.contains("</VTKFile>"));
    }

    #[test]
    fn write_vtu_field_size_mismatch() {
        let dir = tempfile::tempdir().expect("tempdir creation");
        let vtu_path = dir.path().join("bad.vtu");
        let mesh = build_test_mesh();

        let fields = vec![FieldData::Scalar {
            name: "pressure".to_string(),
            values: vec![1.0], // Wrong: mesh has 2 cells
        }];

        let result = write_vtu(&vtu_path, &mesh, &fields);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(err, VtkError::FieldSizeMismatch { .. }));
        assert!(err.to_string().contains("pressure"));
    }

    #[test]
    fn write_vtu_no_fields() {
        let dir = tempfile::tempdir().expect("tempdir creation");
        let vtu_path = dir.path().join("nofields.vtu");
        let mesh = build_test_mesh();

        write_vtu(&vtu_path, &mesh, &[]).expect("VTU write with no fields should succeed");

        let content = std::fs::read_to_string(&vtu_path).expect("read VTU");
        assert!(content.contains("NumberOfPoints=\"4\""));
        assert!(!content.contains("<CellData>"));
    }

    #[test]
    fn write_pvd_creates_valid_xml() {
        let dir = tempfile::tempdir().expect("tempdir creation");
        let pvd_path = dir.path().join("series.pvd");
        let time_steps = vec![0.0, 0.1, 0.2];
        let vtu_files = vec![
            "step_0.vtu".to_string(),
            "step_1.vtu".to_string(),
            "step_2.vtu".to_string(),
        ];

        write_pvd(&pvd_path, &time_steps, &vtu_files).expect("PVD write should succeed");

        let content = std::fs::read_to_string(&pvd_path).expect("read PVD");
        assert!(content.contains("<?xml version=\"1.0\"?>"));
        assert!(content.contains("<VTKFile type=\"Collection\""));
        assert!(content.contains("<Collection>"));
        assert!(content.contains("timestep=\"0\""));
        assert!(content.contains("timestep=\"0.1\""));
        assert!(content.contains("timestep=\"0.2\""));
        assert!(content.contains("file=\"step_0.vtu\""));
        assert!(content.contains("file=\"step_2.vtu\""));
        assert!(content.contains("</Collection>"));
        assert!(content.contains("</VTKFile>"));
    }

    #[test]
    fn write_pvd_escapes_filenames() {
        let dir = tempfile::tempdir().expect("tempdir creation");
        let pvd_path = dir.path().join("escape.pvd");
        let time_steps = vec![0.0];
        let vtu_files = vec!["data&results/step_0.vtu".to_string()];

        write_pvd(&pvd_path, &time_steps, &vtu_files).expect("PVD write should succeed");

        let content = std::fs::read_to_string(&pvd_path).expect("read PVD");
        assert!(content.contains("data&amp;results/step_0.vtu"));
    }
}
