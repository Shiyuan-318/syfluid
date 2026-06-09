//! Gmsh ASCII v4 format reader.
//!
//! This module parses Gmsh `.msh` files in ASCII format version 4.x and
//! constructs a [`Mesh`](crate::mesh::Mesh) from the node and element
//! data. Physical groups are mapped to boundary patches.
//!
//! # Supported element types
//!
//! | Gmsh ID | Element        | Usage                          |
//! |---------|----------------|--------------------------------|
//! | 1       | 2-node line    | Boundary face (2D)             |
//! | 2       | 3-node triangle| Face (3D) / Cell (2D)          |
//! | 3       | 4-node quad    | Face (3D) / Cell (2D)          |
//! | 4       | 4-node tet     | Cell (3D)                      |
//! | 5       | 8-node hex     | Cell (3D)                      |

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read};

use crate::mesh::{BoundaryPatch, BoundaryType, Cell, Face, Mesh, MeshError, Node};

/// Gmsh element type identifiers.
const ELEM_LINE: i32 = 1;
const ELEM_TRIANGLE: i32 = 2;
const ELEM_QUAD: i32 = 3;
const ELEM_TET: i32 = 4;
const ELEM_HEX: i32 = 5;

/// Reads a Gmsh ASCII v4 `.msh` file and returns a [`Mesh`].
///
/// # Arguments
///
/// * `reader` - Any reader implementing [`Read`] (e.g. `File`, `Cursor`).
///
/// # Errors
///
/// Returns [`MeshError`] if the file format is invalid, required sections
/// are missing, or element types are unsupported.
///
/// # Examples
///
/// ```ignore
/// use std::fs::File;
/// use syfluid::mesh::io_gmsh::read_gmsh;
///
/// let file = File::open("mesh.msh")?;
/// let mesh = read_gmsh(file)?;
/// ```
pub fn read_gmsh<R: Read>(reader: R) -> Result<Mesh, MeshError> {
    let buf_reader = BufReader::new(reader);
    let mut lines = buf_reader.lines();

    let mut format_version: f64 = 0.0;
    let mut nodes_raw: Vec<(i64, [f64; 3])> = Vec::new();
    let mut elements_raw: Vec<GmshElement> = Vec::new();
    let mut physical_names: HashMap<(i32, i32), String> = HashMap::new();

    // Parse sections
    while let Some(line_result) = lines.next() {
        let line = line_result.map_err(|e| MeshError::IoError(e.to_string()))?;
        let trimmed = line.trim();

        match trimmed {
            "$MeshFormat" => {
                let fmt_line = next_nonempty_line(&mut lines)?;
                let parts: Vec<&str> = fmt_line.split_whitespace().collect();
                if parts.len() < 3 {
                    return Err(MeshError::InvalidFormat(
                        "Invalid $MeshFormat section".to_string(),
                    ));
                }
                format_version = parts[0]
                    .parse::<f64>()
                    .map_err(|_| MeshError::InvalidFormat("Invalid format version".to_string()))?;
                let file_type: i32 = parts[1]
                    .parse::<i32>()
                    .map_err(|_| MeshError::InvalidFormat("Invalid file type".to_string()))?;
                let _format_ascii = file_type == 0;
                if file_type != 0 {
                    return Err(MeshError::InvalidFormat(
                        "Only ASCII Gmsh format is supported".to_string(),
                    ));
                }
                // Read $EndMeshFormat
                consume_until_end(&mut lines, "$EndMeshFormat")?;
            }
            "$PhysicalNames" => {
                let count_line = next_nonempty_line(&mut lines)?;
                let count: usize = count_line
                    .trim()
                    .parse()
                    .map_err(|_| MeshError::InvalidFormat("Invalid physical name count".to_string()))?;
                for _ in 0..count {
                    let pline = next_nonempty_line(&mut lines)?;
                    let parts: Vec<&str> = pline.split_whitespace().collect();
                    if parts.len() >= 3 {
                        let dim: i32 = parts[0]
                            .parse()
                            .map_err(|_| MeshError::InvalidFormat("Invalid physical dimension".to_string()))?;
                        let tag: i32 = parts[1]
                            .parse()
                            .map_err(|_| MeshError::InvalidFormat("Invalid physical tag".to_string()))?;
                        // Name may be quoted
                        let name = parts[2..].join(" ").trim_matches('"').to_string();
                        physical_names.insert((dim, tag), name);
                    }
                }
                consume_until_end(&mut lines, "$EndPhysicalNames")?;
            }
            "$Nodes" => {
                let header_line = next_nonempty_line(&mut lines)?;
                let header_parts: Vec<&str> = header_line.split_whitespace().collect();
                if header_parts.len() < 2 {
                    return Err(MeshError::InvalidFormat(
                        "Invalid $Nodes header".to_string(),
                    ));
                }

                let num_entity_blocks: usize = header_parts[0]
                    .parse()
                    .map_err(|_| MeshError::InvalidFormat("Invalid node block count".to_string()))?;
                let _num_nodes: usize = header_parts[1]
                    .parse()
                    .map_err(|_| MeshError::InvalidFormat("Invalid node count".to_string()))?;

                let mut min_z = f64::MAX;
                let mut max_z = f64::MIN;

                for _ in 0..num_entity_blocks {
                    let block_line = next_nonempty_line(&mut lines)?;
                    let bp: Vec<&str> = block_line.split_whitespace().collect();
                    if bp.len() < 4 {
                        return Err(MeshError::InvalidFormat(
                            "Invalid node block header".to_string(),
                        ));
                    }
                    // entity_dim, entity_tag, parametric, num_nodes_in_block
                    let num_in_block: usize = bp[3]
                        .parse()
                        .map_err(|_| MeshError::InvalidFormat("Invalid block node count".to_string()))?;

                    // Read node tags
                    let mut node_tags: Vec<i64> = Vec::with_capacity(num_in_block);
                    let mut tags_read = 0;
                    while tags_read < num_in_block {
                        let tl = next_nonempty_line(&mut lines)?;
                        for p in tl.split_whitespace() {
                            if tags_read < num_in_block {
                                let tag: i64 = p
                                    .parse()
                                    .map_err(|_| MeshError::InvalidFormat("Invalid node tag".to_string()))?;
                                node_tags.push(tag);
                                tags_read += 1;
                            }
                        }
                    }

                    // Read node coordinates
                    let mut coords: Vec<[f64; 3]> = Vec::with_capacity(num_in_block);
                    let mut coords_read = 0;
                    while coords_read < num_in_block {
                        let cl = next_nonempty_line(&mut lines)?;
                        for chunk in cl.split_whitespace().collect::<Vec<_>>().chunks(3) {
                            if coords_read < num_in_block && chunk.len() >= 3 {
                                let x: f64 = chunk[0]
                                    .parse()
                                    .map_err(|_| MeshError::InvalidFormat("Invalid node x".to_string()))?;
                                let y: f64 = chunk[1]
                                    .parse()
                                    .map_err(|_| MeshError::InvalidFormat("Invalid node y".to_string()))?;
                                let z: f64 = chunk[2]
                                    .parse()
                                    .map_err(|_| MeshError::InvalidFormat("Invalid node z".to_string()))?;
                                coords.push([x, y, z]);
                                if z < min_z {
                                    min_z = z;
                                }
                                if z > max_z {
                                    max_z = z;
                                }
                                coords_read += 1;
                            }
                        }
                    }

                    for (i, &tag) in node_tags.iter().enumerate() {
                        if i < coords.len() {
                            nodes_raw.push((tag, coords[i]));
                        }
                    }
                }
                consume_until_end(&mut lines, "$EndNodes")?;

                // Detect 2D: if all z-coordinates are (nearly) the same
                // We'll set dimension later
                let _z_range = max_z - min_z;
            }
            "$Elements" => {
                let header_line = next_nonempty_line(&mut lines)?;
                let hp: Vec<&str> = header_line.split_whitespace().collect();
                if hp.len() < 2 {
                    return Err(MeshError::InvalidFormat(
                        "Invalid $Elements header".to_string(),
                    ));
                }
                let num_entity_blocks: usize = hp[0]
                    .parse()
                    .map_err(|_| MeshError::InvalidFormat("Invalid element block count".to_string()))?;
                let _num_elements: usize = hp[1]
                    .parse()
                    .map_err(|_| MeshError::InvalidFormat("Invalid element count".to_string()))?;

                for _ in 0..num_entity_blocks {
                    let block_line = next_nonempty_line(&mut lines)?;
                    let bp: Vec<&str> = block_line.split_whitespace().collect();
                    if bp.len() < 4 {
                        return Err(MeshError::InvalidFormat(
                            "Invalid element block header".to_string(),
                        ));
                    }
                    let entity_dim: i32 = bp[0]
                        .parse()
                        .map_err(|_| MeshError::InvalidFormat("Invalid entity dim".to_string()))?;
                    let entity_tag: i32 = bp[1]
                        .parse()
                        .map_err(|_| MeshError::InvalidFormat("Invalid entity tag".to_string()))?;
                    let elem_type: i32 = bp[2]
                        .parse()
                        .map_err(|_| MeshError::InvalidFormat("Invalid element type".to_string()))?;
                    let num_in_block: usize = bp[3]
                        .parse()
                        .map_err(|_| MeshError::InvalidFormat("Invalid block element count".to_string()))?;

                    for _ in 0..num_in_block {
                        let el = next_nonempty_line(&mut lines)?;
                        let ep: Vec<&str> = el.split_whitespace().collect();
                        if ep.is_empty() {
                            continue;
                        }
                        let elem_tag: i32 = ep[0]
                            .parse()
                            .map_err(|_| MeshError::InvalidFormat("Invalid element tag".to_string()))?;
                        let node_count = match elem_type {
                            ELEM_LINE => 2,
                            ELEM_TRIANGLE => 3,
                            ELEM_QUAD => 4,
                            ELEM_TET => 4,
                            ELEM_HEX => 8,
                            _ => {
                                // Skip unsupported element types
                                continue;
                            }
                        };
                        if ep.len() < 1 + node_count {
                            continue;
                        }
                        let node_indices: Vec<usize> = ep[1..1 + node_count]
                            .iter()
                            .filter_map(|s| s.parse::<usize>().ok())
                            .collect();

                        elements_raw.push(GmshElement {
                            tag: elem_tag,
                            elem_type,
                            entity_dim,
                            entity_tag,
                            node_indices,
                        });
                    }
                }
                consume_until_end(&mut lines, "$EndElements")?;
            }
            _ => {
                // Skip unknown sections
                if trimmed.starts_with('$') && !trimmed.starts_with("$End") {
                    let end_tag = format!("$End{}", &trimmed[1..]);
                    consume_until_end(&mut lines, &end_tag)?;
                }
            }
        }
    }

    if format_version < 4.0 {
        return Err(MeshError::InvalidFormat(format!(
            "Expected Gmsh format version 4.x, got {}",
            format_version
        )));
    }

    build_mesh(nodes_raw, elements_raw, physical_names)
}

/// Intermediate representation of a Gmsh element during parsing.
struct GmshElement {
    #[allow(dead_code)]
    tag: i32,
    elem_type: i32,
    entity_dim: i32,
    entity_tag: i32,
    node_indices: Vec<usize>,
}

/// Reads lines until an end tag is found.
fn consume_until_end<L: Iterator<Item = Result<String, io::Error>>>(
    lines: &mut L,
    end_tag: &str,
) -> Result<(), MeshError> {
    while let Some(line_result) = lines.next() {
        let line = line_result.map_err(|e| MeshError::IoError(e.to_string()))?;
        if line.trim() == end_tag {
            return Ok(());
        }
    }
    Err(MeshError::InvalidFormat(format!(
        "Expected {} not found",
        end_tag
    )))
}

/// Returns the next non-empty, non-comment line.
fn next_nonempty_line<L: Iterator<Item = Result<String, io::Error>>>(
    lines: &mut L,
) -> Result<String, MeshError> {
    while let Some(line_result) = lines.next() {
        let line = line_result.map_err(|e| MeshError::IoError(e.to_string()))?;
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    Err(MeshError::InvalidFormat("Unexpected end of file".to_string()))
}

/// Constructs a [`Mesh`] from raw Gmsh data.
fn build_mesh(
    nodes_raw: Vec<(i64, [f64; 3])>,
    elements_raw: Vec<GmshElement>,
    physical_names: HashMap<(i32, i32), String>,
) -> Result<Mesh, MeshError> {
    // Build node index mapping: Gmsh 1-based tag -> 0-based index
    let mut gmsh_to_local: HashMap<i64, usize> = HashMap::with_capacity(nodes_raw.len());
    let mut nodes: Vec<Node> = Vec::with_capacity(nodes_raw.len());

    for (i, (tag, coords)) in nodes_raw.iter().enumerate() {
        gmsh_to_local.insert(*tag, i);
        nodes.push(Node::new(i, *coords));
    }

    // Remap element node indices from Gmsh tags to local indices
    let mut elements_remapped: Vec<GmshElementRemapped> = Vec::new();
    for elem in &elements_raw {
        let local_nodes: Vec<usize> = elem
            .node_indices
            .iter()
            .filter_map(|&n| gmsh_to_local.get(&(n as i64)).copied())
            .collect();
        if local_nodes.len() != elem.node_indices.len() {
            // Some node references could not be resolved; skip
            continue;
        }
        elements_remapped.push(GmshElementRemapped {
            elem_type: elem.elem_type,
            entity_dim: elem.entity_dim,
            entity_tag: elem.entity_tag,
            node_indices: local_nodes,
        });
    }

    // Determine mesh dimension from element types present
    let has_3d_cells = elements_remapped
        .iter()
        .any(|e| e.elem_type == ELEM_TET || e.elem_type == ELEM_HEX);
    let dimension = if has_3d_cells { 3 } else { 2 };

    // Classify elements into cells and faces based on dimension
    let (cell_elems, face_elems) = classify_elements(&elements_remapped, dimension);

    if cell_elems.is_empty() {
        return Err(MeshError::InvalidFormat(
            "No cell elements found in mesh".to_string(),
        ));
    }

    // Build cells
    let mut cells: Vec<Cell> = Vec::with_capacity(cell_elems.len());
    for (i, ce) in cell_elems.iter().enumerate() {
        let center = compute_cell_center(&nodes, &ce.node_indices);
        cells.push(Cell::new(i, center, 0.0, Vec::new(), Vec::new(), ce.node_indices.clone()));
    }

    // Build faces and connect to cells
    let (faces, boundary_elems) = build_faces_and_connect(&cell_elems, &face_elems, &nodes, &mut cells, dimension)?;

    // Build boundary patches from physical groups
    let boundary_patches = build_boundary_patches(&boundary_elems, &physical_names, dimension);

    // Compute cell volumes
    compute_volumes(&mut cells, &faces, &nodes, dimension);

    Ok(Mesh {
        nodes,
        faces,
        cells,
        boundary_patches,
        dimension,
    })
}

struct GmshElementRemapped {
    elem_type: i32,
    entity_dim: i32,
    entity_tag: i32,
    node_indices: Vec<usize>,
}

/// Splits elements into cell elements and face (boundary) elements based
/// on mesh dimension.
fn classify_elements(
    elements: &[GmshElementRemapped],
    dimension: usize,
) -> (Vec<GmshElementRemapped>, Vec<GmshElementRemapped>) {
    let mut cells = Vec::new();
    let mut faces = Vec::new();

    for elem in elements {
        let is_cell = match dimension {
            3 => elem.elem_type == ELEM_TET || elem.elem_type == ELEM_HEX,
            2 => elem.elem_type == ELEM_TRIANGLE || elem.elem_type == ELEM_QUAD,
            _ => false,
        };
        let is_face = match dimension {
            3 => elem.elem_type == ELEM_TRIANGLE || elem.elem_type == ELEM_QUAD,
            2 => elem.elem_type == ELEM_LINE,
            _ => false,
        };

        if is_cell {
            cells.push(GmshElementRemapped {
                elem_type: elem.elem_type,
                entity_dim: elem.entity_dim,
                entity_tag: elem.entity_tag,
                node_indices: elem.node_indices.clone(),
            });
        } else if is_face {
            faces.push(GmshElementRemapped {
                elem_type: elem.elem_type,
                entity_dim: elem.entity_dim,
                entity_tag: elem.entity_tag,
                node_indices: elem.node_indices.clone(),
            });
        }
    }

    (cells, faces)
}

/// Computes the centroid of a set of nodes by averaging their coordinates.
fn compute_cell_center(nodes: &[Node], node_indices: &[usize]) -> [f64; 3] {
    if node_indices.is_empty() {
        return [0.0; 3];
    }
    let mut sum = [0.0; 3];
    for &ni in node_indices {
        if ni < nodes.len() {
            sum[0] += nodes[ni].coords[0];
            sum[1] += nodes[ni].coords[1];
            sum[2] += nodes[ni].coords[2];
        }
    }
    let n = node_indices.len() as f64;
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

/// Builds faces from cell element faces, connects them to cells, and
/// identifies boundary faces.
fn build_faces_and_connect(
    cell_elems: &[GmshElementRemapped],
    boundary_face_elems: &[GmshElementRemapped],
    nodes: &[Node],
    cells: &mut Vec<Cell>,
    dimension: usize,
) -> Result<(Vec<Face>, Vec<GmshElementRemapped>), MeshError> {
    // Map from sorted face-node-set to (cell_index, local_face_index, node_indices)
    let mut face_map: HashMap<Vec<usize>, Vec<(usize, Vec<usize>)>> = HashMap::new();

    // Extract faces from each cell
    for (cell_idx, cell_elem) in cell_elems.iter().enumerate() {
        let cell_faces = extract_cell_faces(&cell_elem.node_indices, cell_elem.elem_type, dimension);
        for (local_fi, face_nodes) in cell_faces.into_iter().enumerate() {
            let mut sorted = face_nodes.clone();
            sorted.sort_unstable();
            face_map
                .entry(sorted)
                .or_default()
                .push((cell_idx, face_nodes));
            // Track local face index for this cell
            let _ = local_fi;
        }
    }

    // Build face-node-set for boundary face elements
    let mut boundary_node_sets: HashMap<Vec<usize>, &GmshElementRemapped> = HashMap::new();
    for bfe in boundary_face_elems {
        let mut sorted = bfe.node_indices.clone();
        sorted.sort_unstable();
        boundary_node_sets.insert(sorted, bfe);
    }

    let mut faces: Vec<Face> = Vec::new();
    let mut boundary_elems_out: Vec<GmshElementRemapped> = Vec::new();

    for (sorted_key, entries) in &face_map {
        if entries.len() == 2 {
            // Internal face
            let (owner_idx, owner_nodes) = &entries[0];
            let (neighbor_idx, _neighbor_nodes) = &entries[1];

            let center = compute_face_center(nodes, owner_nodes);
            let area_vector = compute_face_area_vector(nodes, owner_nodes, &cells[*owner_idx].center, dimension);

            let face_idx = faces.len();
            faces.push(Face::new(
                face_idx,
                *owner_idx,
                Some(*neighbor_idx),
                area_vector,
                center,
                owner_nodes.clone(),
            ));

            cells[*owner_idx].face_indices.push(face_idx);
            cells[*neighbor_idx].face_indices.push(face_idx);
            cells[*owner_idx].neighbor_indices.push(*neighbor_idx);
            cells[*neighbor_idx].neighbor_indices.push(*owner_idx);
        } else if entries.len() == 1 {
            // Boundary face
            let (owner_idx, owner_nodes) = &entries[0];

            let center = compute_face_center(nodes, owner_nodes);
            let area_vector = compute_face_area_vector(nodes, owner_nodes, &cells[*owner_idx].center, dimension);

            let face_idx = faces.len();
            faces.push(Face::new(
                face_idx,
                *owner_idx,
                None,
                area_vector,
                center,
                owner_nodes.clone(),
            ));

            cells[*owner_idx].face_indices.push(face_idx);

            // Check if this boundary face matches a Gmsh boundary element
            let bfe_data = if let Some(&bfe) = boundary_node_sets.get(sorted_key) {
                (bfe.elem_type, bfe.entity_dim, bfe.entity_tag)
            } else {
                // Create a default boundary element with entity_tag from the cell's entity
                (0, (dimension - 1) as i32, cell_elems[*owner_idx].entity_tag)
            };
            boundary_elems_out.push(GmshElementRemapped {
                elem_type: bfe_data.0,
                entity_dim: bfe_data.1,
                entity_tag: bfe_data.2,
                node_indices: vec![face_idx], // Store face index instead of node indices
            });
        }
    }

    // Also add boundary face elements that weren't matched (shouldn't happen normally)
    // but we handle them by creating boundary patches from unmatched elements
    for bfe in boundary_face_elems {
        let mut sorted = bfe.node_indices.clone();
        sorted.sort_unstable();
        if !face_map.contains_key(&sorted) {
            // This boundary element wasn't matched to any cell face
            // This can happen if the mesh has boundary elements not connected to cells
            boundary_elems_out.push(GmshElementRemapped {
                elem_type: bfe.elem_type,
                entity_dim: bfe.entity_dim,
                entity_tag: bfe.entity_tag,
                node_indices: bfe.node_indices.clone(),
            });
        }
    }

    Ok((faces, boundary_elems_out))
}

/// Extracts the faces of a cell element as lists of node indices.
fn extract_cell_faces(node_indices: &[usize], elem_type: i32, dimension: usize) -> Vec<Vec<usize>> {
    match (elem_type, dimension) {
        (ELEM_TET, 3) => extract_tet_faces(node_indices),
        (ELEM_HEX, 3) => extract_hex_faces(node_indices),
        (ELEM_TRIANGLE, 2) => extract_tri_edges(node_indices),
        (ELEM_QUAD, 2) => extract_quad_edges(node_indices),
        _ => Vec::new(),
    }
}

/// Tetrahedron: 4 triangular faces.
fn extract_tet_faces(n: &[usize]) -> Vec<Vec<usize>> {
    if n.len() < 4 {
        return Vec::new();
    }
    vec![
        vec![n[0], n[1], n[2]],
        vec![n[0], n[1], n[3]],
        vec![n[1], n[2], n[3]],
        vec![n[0], n[2], n[3]],
    ]
}

/// Hexahedron: 6 quadrilateral faces.
fn extract_hex_faces(n: &[usize]) -> Vec<Vec<usize>> {
    if n.len() < 8 {
        return Vec::new();
    }
    // Gmsh hex node ordering:
    // 0-3 bottom face, 4-7 top face
    vec![
        vec![n[0], n[3], n[2], n[1]], // bottom (z-)
        vec![n[4], n[5], n[6], n[7]], // top (z+)
        vec![n[0], n[1], n[5], n[4]], // front (y-)
        vec![n[2], n[3], n[7], n[6]], // back (y+)
        vec![n[0], n[4], n[7], n[3]], // left (x-)
        vec![n[1], n[2], n[6], n[5]], // right (x+)
    ]
}

/// Triangle: 3 edges.
fn extract_tri_edges(n: &[usize]) -> Vec<Vec<usize>> {
    if n.len() < 3 {
        return Vec::new();
    }
    vec![
        vec![n[0], n[1]],
        vec![n[1], n[2]],
        vec![n[2], n[0]],
    ]
}

/// Quad: 4 edges.
fn extract_quad_edges(n: &[usize]) -> Vec<Vec<usize>> {
    if n.len() < 4 {
        return Vec::new();
    }
    vec![
        vec![n[0], n[1]],
        vec![n[1], n[2]],
        vec![n[2], n[3]],
        vec![n[3], n[0]],
    ]
}

/// Computes the centroid of a face from its node indices.
fn compute_face_center(nodes: &[Node], face_nodes: &[usize]) -> [f64; 3] {
    if face_nodes.is_empty() {
        return [0.0; 3];
    }
    let mut sum = [0.0; 3];
    for &ni in face_nodes {
        if ni < nodes.len() {
            sum[0] += nodes[ni].coords[0];
            sum[1] += nodes[ni].coords[1];
            sum[2] += nodes[ni].coords[2];
        }
    }
    let n = face_nodes.len() as f64;
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

/// Computes the area vector of a face (outward normal × area).
fn compute_face_area_vector(
    nodes: &[Node],
    face_nodes: &[usize],
    owner_center: &[f64; 3],
    dimension: usize,
) -> [f64; 3] {
    if face_nodes.len() < 2 {
        return [0.0, 0.0, 0.0];
    }

    let mut area_vec = if dimension == 2 {
        // 2D: face is a line segment, area vector is the normal in the xy-plane
        compute_2d_face_area_vector(nodes, face_nodes)
    } else if face_nodes.len() == 3 {
        // Triangle face
        compute_tri_area_vector(nodes, face_nodes)
    } else if face_nodes.len() == 4 {
        // Quad face: split into two triangles
        compute_quad_area_vector(nodes, face_nodes)
    } else {
        [0.0; 3]
    };

    // Ensure the area vector points away from the owner cell
    let fc = compute_face_center(nodes, face_nodes);
    let to_face = [
        fc[0] - owner_center[0],
        fc[1] - owner_center[1],
        fc[2] - owner_center[2],
    ];
    let dot = area_vec[0] * to_face[0] + area_vec[1] * to_face[1] + area_vec[2] * to_face[2];
    if dot < 0.0 {
        area_vec[0] = -area_vec[0];
        area_vec[1] = -area_vec[1];
        area_vec[2] = -area_vec[2];
    }

    area_vec
}

/// Computes the area vector for a 2D edge (line segment).
fn compute_2d_face_area_vector(nodes: &[Node], face_nodes: &[usize]) -> [f64; 3] {
    if face_nodes.len() < 2 {
        return [0.0; 3];
    }
    let n0 = &nodes[face_nodes[0]];
    let n1 = &nodes[face_nodes[1]];
    let dx = n1.coords[0] - n0.coords[0];
    let dy = n1.coords[1] - n0.coords[1];
    // Normal in 2D: rotate edge 90° counterclockwise
    [-dy, dx, 0.0]
}

/// Computes the area vector for a triangular face.
fn compute_tri_area_vector(nodes: &[Node], face_nodes: &[usize]) -> [f64; 3] {
    if face_nodes.len() < 3 {
        return [0.0; 3];
    }
    let n0 = &nodes[face_nodes[0]];
    let n1 = &nodes[face_nodes[1]];
    let n2 = &nodes[face_nodes[2]];

    let e1 = [
        n1.coords[0] - n0.coords[0],
        n1.coords[1] - n0.coords[1],
        n1.coords[2] - n0.coords[2],
    ];
    let e2 = [
        n2.coords[0] - n0.coords[0],
        n2.coords[1] - n0.coords[1],
        n2.coords[2] - n0.coords[2],
    ];

    cross_product(&e1, &e2)
}

/// Computes the area vector for a quadrilateral face by splitting into
/// two triangles.
fn compute_quad_area_vector(nodes: &[Node], face_nodes: &[usize]) -> [f64; 3] {
    if face_nodes.len() < 4 {
        return [0.0; 3];
    }
    let tri1 = compute_tri_area_vector(nodes, &[face_nodes[0], face_nodes[1], face_nodes[2]]);
    let tri2 = compute_tri_area_vector(nodes, &[face_nodes[0], face_nodes[2], face_nodes[3]]);
    [
        tri1[0] + tri2[0],
        tri1[1] + tri2[1],
        tri1[2] + tri2[2],
    ]
}

/// Computes the cross product of two 3D vectors.
fn cross_product(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Builds boundary patches from boundary face elements and physical names.
fn build_boundary_patches(
    boundary_elems: &[GmshElementRemapped],
    physical_names: &HashMap<(i32, i32), String>,
    dimension: usize,
) -> Vec<BoundaryPatch> {
    // Group by entity_tag
    let mut patch_map: HashMap<i32, Vec<usize>> = HashMap::new();
    for be in boundary_elems {
        let face_idx = if be.node_indices.len() == 1 {
            be.node_indices[0]
        } else {
            // For unmatched boundary elements, we can't directly map to face indices
            // Skip these for now
            continue;
        };
        patch_map
            .entry(be.entity_tag)
            .or_default()
            .push(face_idx);
    }

    let mut patches = Vec::new();
    for (tag, face_indices) in patch_map {
        let name = physical_names
            .get(&((dimension - 1) as i32, tag))
            .cloned()
            .unwrap_or_else(|| format!("patch_{}", tag));

        let bc_type = guess_bc_type(&name);

        patches.push(BoundaryPatch::new(name, face_indices, bc_type));
    }

    patches.sort_by(|a, b| a.name.cmp(&b.name));
    patches
}

/// Guesses the boundary condition type from the patch name.
fn guess_bc_type(name: &str) -> BoundaryType {
    let lower = name.to_lowercase();
    if lower.contains("inlet") {
        BoundaryType::VelocityInlet
    } else if lower.contains("outlet") {
        BoundaryType::PressureOutlet
    } else if lower.contains("wall") {
        BoundaryType::Wall
    } else if lower.contains("symmetry") || lower.contains("sym") {
        BoundaryType::Symmetry
    } else if lower.contains("periodic") {
        BoundaryType::Periodic
    } else if lower.contains("outflow") {
        BoundaryType::Outflow
    } else if lower.contains("far") {
        BoundaryType::FarField
    } else if lower.contains("empty") {
        BoundaryType::Empty
    } else {
        BoundaryType::Wall // Default to wall
    }
}

/// Computes cell volumes from face area vectors.
fn compute_volumes(
    cells: &mut Vec<Cell>,
    faces: &[Face],
    nodes: &[Node],
    dimension: usize,
) {
    for cell in cells.iter_mut() {
        if dimension == 2 {
            cell.volume = compute_2d_cell_volume(cell, nodes);
        } else {
            cell.volume = compute_3d_cell_volume(cell, faces);
        }
    }
}

/// Computes the area of a 2D cell (polygon) using the shoelace formula.
fn compute_2d_cell_volume(cell: &Cell, nodes: &[Node]) -> f64 {
    if cell.node_indices.len() < 3 {
        return 0.0;
    }
    let mut area = 0.0;
    let n = cell.node_indices.len();
    for i in 0..n {
        let j = (i + 1) % n;
        let pi = &nodes[cell.node_indices[i]];
        let pj = &nodes[cell.node_indices[j]];
        area += pi.coords[0] * pj.coords[1] - pj.coords[0] * pi.coords[1];
    }
    area.abs() / 2.0
}

/// Computes the volume of a 3D cell using the divergence theorem:
/// V = (1/3) * Σ (face_center · face_area_vector) for all faces.
fn compute_3d_cell_volume(cell: &Cell, faces: &[Face]) -> f64 {
    let mut volume = 0.0;
    for &fi in &cell.face_indices {
        if fi < faces.len() {
            let face = &faces[fi];
            let dot = face.center[0] * face.area_vector[0]
                + face.center[1] * face.area_vector[1]
                + face.center[2] * face.area_vector[2];
            volume += dot;
        }
    }
    (volume / 3.0).abs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_read_simple_2d_mesh() {
        // Two triangles sharing an edge, forming a unit square.
        // Node 1: (0,0,0), Node 2: (1,0,0), Node 3: (1,1,0), Node 4: (0,1,0)
        // Cell 1: tri(1,2,3), Cell 2: tri(1,3,4)
        // Boundary edges: (1,2), (2,3), (3,4), (4,1)
        let msh = "\
$MeshFormat
4.1 0 8
$EndMeshFormat
$Nodes
1 4 1 4
0 1 0 4
1 2 3 4
0.0 0.0 0.0
1.0 0.0 0.0
1.0 1.0 0.0
0.0 1.0 0.0
$EndNodes
$Elements
2 6 1 6
0 1 1 4
1 1 2
2 2 3
3 3 4
4 4 1
2 1 2 2
5 1 2 3
6 1 3 4
$EndElements
";
        let cursor = Cursor::new(msh);
        let result = read_gmsh(cursor);
        assert!(result.is_ok(), "read_gmsh failed: {:?}", result.err());
        let mesh = result.expect("ok");
        assert_eq!(mesh.dimension, 2);
        assert_eq!(mesh.nodes.len(), 4);
        assert_eq!(mesh.cells.len(), 2);
    }

    #[test]
    fn test_read_mesh_format_validation() {
        let msh = "\
$MeshFormat
2.2 0 8
$EndMeshFormat
";
        let cursor = Cursor::new(msh);
        let result = read_gmsh(cursor);
        assert!(result.is_err());
    }

    #[test]
    fn test_read_binary_format_rejected() {
        let msh = "\
$MeshFormat
4.1 1 8
$EndMeshFormat
";
        let cursor = Cursor::new(msh);
        let result = read_gmsh(cursor);
        assert!(result.is_err());
    }

    #[test]
    fn test_guess_bc_type() {
        assert_eq!(guess_bc_type("inlet"), BoundaryType::VelocityInlet);
        assert_eq!(guess_bc_type("outlet"), BoundaryType::PressureOutlet);
        assert_eq!(guess_bc_type("walls"), BoundaryType::Wall);
        assert_eq!(guess_bc_type("symmetry_plane"), BoundaryType::Symmetry);
        assert_eq!(guess_bc_type("periodic_1"), BoundaryType::Periodic);
        assert_eq!(guess_bc_type("farfield"), BoundaryType::FarField);
        assert_eq!(guess_bc_type("empty_sides"), BoundaryType::Empty);
        assert_eq!(guess_bc_type("unknown_patch"), BoundaryType::Wall);
    }

    #[test]
    fn test_cross_product() {
        let a = [1.0, 0.0, 0.0];
        let b = [0.0, 1.0, 0.0];
        let c = cross_product(&a, &b);
        assert!((c[0] - 0.0).abs() < 1e-12);
        assert!((c[1] - 0.0).abs() < 1e-12);
        assert!((c[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_extract_tet_faces() {
        let nodes = vec![0, 1, 2, 3];
        let faces = extract_tet_faces(&nodes);
        assert_eq!(faces.len(), 4);
        for f in &faces {
            assert_eq!(f.len(), 3);
        }
    }

    #[test]
    fn test_extract_hex_faces() {
        let nodes = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let faces = extract_hex_faces(&nodes);
        assert_eq!(faces.len(), 6);
        for f in &faces {
            assert_eq!(f.len(), 4);
        }
    }

    #[test]
    fn test_extract_tri_edges() {
        let nodes = vec![0, 1, 2];
        let edges = extract_tri_edges(&nodes);
        assert_eq!(edges.len(), 3);
        for e in &edges {
            assert_eq!(e.len(), 2);
        }
    }

    #[test]
    fn test_extract_quad_edges() {
        let nodes = vec![0, 1, 2, 3];
        let edges = extract_quad_edges(&nodes);
        assert_eq!(edges.len(), 4);
        for e in &edges {
            assert_eq!(e.len(), 2);
        }
    }

    #[test]
    fn test_compute_2d_cell_volume() {
        let nodes = vec![
            Node::new(0, [0.0, 0.0, 0.0]),
            Node::new(1, [1.0, 0.0, 0.0]),
            Node::new(2, [1.0, 1.0, 0.0]),
            Node::new(3, [0.0, 1.0, 0.0]),
        ];
        let cell = Cell::new(0, [0.5, 0.5, 0.0], 0.0, vec![], vec![], vec![0, 1, 2, 3]);
        let vol = compute_2d_cell_volume(&cell, &nodes);
        assert!((vol - 1.0).abs() < 1e-12, "volume = {}", vol);
    }
}
